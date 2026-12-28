"""CAFA-6 Raw Dataset Preprocessing & Validation Pipeline.

Handles both extracted CAFA-6 directories and raw Kaggle ZIP archives directly.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import BinaryIO, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

CANONICAL_AA = set("ACDEFGHIKLMNPQRSTVWY")
EXTENDED_AA = set("ACDEFGHIKLMNPQRSTVWYBZUOX")
ASPECT_MAP = {
    "biological_process": "P",
    "molecular_function": "F",
    "cellular_component": "C",
}


class DataSource:
    """Unified reader supporting either an extracted folder or a ZIP archive."""

    def __init__(self, raw_dir: Optional[str] = None, raw_zip: Optional[str] = None):
        self.raw_dir = Path(raw_dir) if raw_dir else None
        self.raw_zip = Path(raw_zip) if raw_zip else None
        self._zf: Optional[zipfile.ZipFile] = None

        resolved_zip = self._resolve_zip(self.raw_zip)
        if self.raw_dir and (self.raw_dir / "IA.tsv").exists():
            self.mode = "dir"
        elif resolved_zip is not None:
            self.mode = "zip"
            self.raw_zip = resolved_zip
            self._zf = zipfile.ZipFile(self.raw_zip, "r")
        else:
            raise FileNotFoundError(
                f"Could not find CAFA-6 data in directory '{raw_dir}' or zip '{raw_zip}'."
            )

    @staticmethod
    def _resolve_zip(zip_path: Optional[Path]) -> Optional[Path]:
        if zip_path is None:
            return None
        if zip_path.exists():
            return zip_path
        name = zip_path.name
        search_roots = [Path.cwd(), Path.cwd().parent, Path.cwd().parent.parent]
        for root in search_roots:
            candidate = root / name
            if candidate.exists():
                return candidate
        return None

    def open(self, rel_path: str) -> BinaryIO:
        if self.mode == "dir":
            return open(self.raw_dir / rel_path, "rb")
        assert self._zf is not None
        return self._zf.open(rel_path)

    def close(self) -> None:
        if self._zf is not None:
            self._zf.close()

    def __enter__(self) -> "DataSource":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def sanitize_sequence(seq: str) -> str:
    """Normalize protein sequence to uppercase standard/extended IUPAC amino acids."""
    seq = seq.strip().upper()
    return "".join(ch if ch in EXTENDED_AA else "X" for ch in seq)


def parse_fasta(stream: BinaryIO, is_train: bool = True) -> Tuple[List[str], List[str], List[int]]:
    """Parse FASTA sequences (UniProt train format or EntryID TaxonID test format)."""
    ids: List[str] = []
    seqs: List[str] = []
    taxons: List[int] = []

    cur_id: Optional[str] = None
    cur_tax: int = -1
    cur_seq: List[str] = []

    for raw_line in stream:
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        if line.startswith(">"):
            if cur_id is not None:
                ids.append(cur_id)
                seqs.append(sanitize_sequence("".join(cur_seq)))
                if not is_train:
                    taxons.append(cur_tax)
            header = line[1:].strip()
            if is_train:
                first_tok = header.split()[0]
                parts = first_tok.split("|")
                cur_id = parts[1] if len(parts) >= 2 else first_tok
            else:
                parts = header.split()
                cur_id = parts[0]
                cur_tax = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else -1
            cur_seq = []
        else:
            cur_seq.append(line)

    if cur_id is not None:
        ids.append(cur_id)
        seqs.append(sanitize_sequence("".join(cur_seq)))
        if not is_train:
            taxons.append(cur_tax)

    return ids, seqs, taxons


def parse_obo(stream: BinaryIO) -> Tuple[Dict[str, Dict[str, str]], List[Tuple[str, str, str]], Dict[str, str]]:
    """Parse go-basic.obo cleanly, dropping obsolete terms, duplicate edges, and self-loops."""
    nodes: Dict[str, Dict[str, str]] = {}
    edge_set: Set[Tuple[str, str, str]] = set()
    alt_id_map: Dict[str, str] = {}

    cur_id: Optional[str] = None
    is_obsolete = False
    cur_ns = ""
    cur_name = ""
    cur_parents: List[Tuple[str, str]] = []
    cur_alts: List[str] = []
    in_term = False

    def flush() -> None:
        if cur_id and not is_obsolete:
            nodes[cur_id] = {
                "namespace": cur_ns,
                "aspect": ASPECT_MAP.get(cur_ns, "U"),
                "name": cur_name,
            }
            for parent, rel in cur_parents:
                if parent != cur_id:
                    edge_set.add((cur_id, parent, rel))
            for alt in cur_alts:
                alt_id_map[alt] = cur_id

    for raw_line in stream:
        line = raw_line.decode("utf-8", errors="replace").strip()
        if line == "[Term]":
            if in_term:
                flush()
            in_term = True
            cur_id, is_obsolete, cur_ns, cur_name = None, False, "", ""
            cur_parents, cur_alts = [], []
        elif line.startswith("[") and line.endswith("]"):
            if in_term:
                flush()
            in_term = False
        elif in_term:
            if line.startswith("id: "):
                cur_id = line[4:].strip()
            elif line.startswith("name: "):
                cur_name = line[6:].strip()
            elif line.startswith("namespace: "):
                cur_ns = line[11:].strip()
            elif line.startswith("is_obsolete: true"):
                is_obsolete = True
            elif line.startswith("alt_id: "):
                cur_alts.append(line[8:].strip())
            elif line.startswith("is_a: "):
                parent = line[6:].split("!")[0].strip()
                cur_parents.append((parent, "is_a"))
            elif line.startswith("relationship: part_of "):
                parent = line[len("relationship: part_of "):].split("!")[0].strip()
                cur_parents.append((parent, "part_of"))

    if in_term:
        flush()

    clean_edges = sorted((c, p, r) for (c, p, r) in edge_set if c in nodes and p in nodes)
    return nodes, clean_edges, alt_id_map


def build_ancestor_map(
    nodes: Dict[str, Dict[str, str]],
    edges: List[Tuple[str, str, str]],
) -> Tuple[Dict[str, Set[str]], Dict[str, Set[str]]]:
    """Compute direct parent map and full transitive ancestor map (same aspect)."""
    parents: Dict[str, Set[str]] = defaultdict(set)
    for child, parent, _ in edges:
        if nodes[child]["aspect"] == nodes[parent]["aspect"]:
            parents[child].add(parent)

    ancestors: Dict[str, Set[str]] = {}

    def get_anc(term: str) -> Set[str]:
        if term in ancestors:
            return ancestors[term]
        res: Set[str] = set()
        stack = list(parents.get(term, ()))
        while stack:
            p = stack.pop()
            if p not in res:
                res.add(p)
                stack.extend(parents.get(p, ()))
        ancestors[term] = res
        return res

    for t in nodes:
        get_anc(t)
    return dict(parents), ancestors


def topological_bottom_up(term_list: List[str], direct_parents: Dict[str, Set[str]]) -> List[int]:
    """Return node indices ordered from leaves (bottom) to roots (top) for True-Path propagation."""
    term_to_idx = {t: i for i, t in enumerate(term_list)}
    n = len(term_list)
    children_count = [0] * n
    parent_indices: List[List[int]] = [[] for _ in range(n)]

    for child_idx, t in enumerate(term_list):
        for p in direct_parents.get(t, ()):
            p_idx = term_to_idx.get(p)
            if p_idx is not None and p_idx != child_idx:
                parent_indices[child_idx].append(p_idx)
                children_count[p_idx] += 1

    queue = deque(i for i in range(n) if children_count[i] == 0)
    order: List[int] = []
    while queue:
        u = queue.popleft()
        order.append(u)
        for p_idx in parent_indices[u]:
            children_count[p_idx] -= 1
            if children_count[p_idx] == 0:
                queue.append(p_idx)

    if len(order) < n:
        seen = set(order)
        order.extend(i for i in range(n) if i not in seen)
    return order


def build_normalized_adjacency(num_nodes: int, edge_pairs: List[Tuple[int, int]]) -> sparse.csr_matrix:
    """Build symmetrically normalized adjacency matrix D^{-1/2} (A + I) D^{-1/2} for GCN."""
    rows: List[int] = []
    cols: List[int] = []
    for u, v in edge_pairs:
        rows.extend([u, v])
        cols.extend([v, u])
    diag = list(range(num_nodes))
    rows.extend(diag)
    cols.extend(diag)

    data = np.ones(len(rows), dtype=np.float32)
    adj = sparse.coo_matrix((data, (rows, cols)), shape=(num_nodes, num_nodes)).tocsr()
    adj.sum_duplicates()
    adj.data[:] = 1.0

    deg = np.asarray(adj.sum(axis=1)).ravel()
    deg_inv_sqrt = np.power(np.maximum(deg, 1e-12), -0.5, dtype=np.float32)
    d_mat = sparse.diags(deg_inv_sqrt)
    return (d_mat @ adj @ d_mat).tocsr()


def run_preprocessing(config: dict, raw_dir: Optional[str] = None, raw_zip: Optional[str] = None) -> dict:
    paths = config["paths"]
    prep_cfg = config["preprocessing"]
    out_dir = Path(paths["processed_dir"])
    reports_dir = Path(paths["reports_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    raw_dir = raw_dir or paths["raw_dir"]
    raw_zip = raw_zip or paths["raw_zip"]

    with DataSource(raw_dir=raw_dir, raw_zip=raw_zip) as src:
        print("[1/7] Parsing Train & Test FASTA sequences...")
        train_ids, train_seqs, _ = parse_fasta(src.open("Train/train_sequences.fasta"), is_train=True)
        test_ids, test_seqs, test_taxons = parse_fasta(src.open("Test/testsuperset.fasta"), is_train=False)

        print("[2/7] Parsing GO Ontology (go-basic.obo)...")
        go_nodes, go_edges, alt_id_map = parse_obo(src.open("Train/go-basic.obo"))
        direct_parents, ancestor_map = build_ancestor_map(go_nodes, go_edges)

        print("[3/7] Loading train_terms.tsv, train_taxonomy.tsv, IA.tsv...")
        terms_df = pd.read_csv(src.open("Train/train_terms.tsv"), sep="\t")
        train_tax_df = pd.read_csv(
            src.open("Train/train_taxonomy.tsv"), sep="\t", header=None, names=["EntryID", "TaxonID"]
        )
        test_tax_list_df = pd.read_csv(src.open("Test/testsuperset-taxon-list.tsv"), sep="\t")
        ia_df = pd.read_csv(src.open("IA.tsv"), sep="\t", header=None, names=["term", "ia"])

    terms_df["term"] = terms_df["term"].map(lambda t: alt_id_map.get(t, t))
    ia_lookup = dict(zip(ia_df["term"], ia_df["ia"].astype(np.float32)))

    train_id_to_idx = {pid: i for i, pid in enumerate(train_ids)}
    tax_lookup = dict(zip(train_tax_df["EntryID"], train_tax_df["TaxonID"].astype(int)))
    train_taxons = [tax_lookup.get(pid, -1) for pid in train_ids]

    print("[4/7] Building protein annotations & True-Path ancestor propagation...")
    raw_term_count = len(terms_df)
    prot_terms: List[Set[str]] = [set() for _ in range(len(train_ids))]
    for pid, term in zip(terms_df["EntryID"].values, terms_df["term"].values):
        idx = train_id_to_idx.get(pid)
        if idx is not None and term in go_nodes:
            prot_terms[idx].add(term)

    if prep_cfg.get("propagate_ancestors", True):
        for i in range(len(prot_terms)):
            expanded = set(prot_terms[i])
            for t in list(prot_terms[i]):
                expanded.update(ancestor_map.get(t, ()))
            prot_terms[i] = expanded

    term_freq = Counter()
    for tset in prot_terms:
        term_freq.update(tset)

    min_freq = int(prep_cfg.get("min_term_freq", 15))
    max_per_aspect = prep_cfg.get("max_terms_per_aspect", {"P": 4000, "F": 1500, "C": 1000})

    selected_terms: List[str] = []
    aspect_term_counts: Dict[str, int] = {}
    for aspect in ("P", "F", "C"):
        candidates = [
            (t, cnt)
            for t, cnt in term_freq.items()
            if go_nodes.get(t, {}).get("aspect") == aspect and cnt >= min_freq
        ]
        candidates.sort(key=lambda x: (-x[1], x[0]))
        cap = max_per_aspect.get(aspect)
        if cap is not None:
            candidates = candidates[: int(cap)]
        selected = [t for t, _ in candidates]
        selected_terms.extend(selected)
        aspect_term_counts[aspect] = len(selected)

    term_to_idx = {t: i for i, t in enumerate(selected_terms)}
    num_terms = len(selected_terms)
    print(
        f"    Selected {num_terms:,} target GO terms "
        f"(P={aspect_term_counts['P']:,}, F={aspect_term_counts['F']:,}, C={aspect_term_counts['C']:,})"
    )

    print("[5/7] Constructing sparse label matrix, GO DAG adjacency & IA weights...")
    y_rows: List[int] = []
    y_cols: List[int] = []
    for i, tset in enumerate(prot_terms):
        for t in tset:
            j = term_to_idx.get(t)
            if j is not None:
                y_rows.append(i)
                y_cols.append(j)

    y_train = sparse.csr_matrix(
        (np.ones(len(y_rows), dtype=np.uint8), (y_rows, y_cols)),
        shape=(len(train_ids), num_terms),
        dtype=np.uint8,
    )

    selected_set = set(selected_terms)
    sub_edge_pairs: List[Tuple[int, int]] = []
    seen_sub_edges: Set[Tuple[int, int]] = set()
    parent_index_list: List[List[int]] = [[] for _ in range(num_terms)]
    for child, parent, _ in go_edges:
        if child in selected_set and parent in selected_set:
            if go_nodes[child]["aspect"] != go_nodes[parent]["aspect"]:
                continue
            ci, pi = term_to_idx[child], term_to_idx[parent]
            if ci != pi and (ci, pi) not in seen_sub_edges:
                seen_sub_edges.add((ci, pi))
                sub_edge_pairs.append((ci, pi))
                parent_index_list[ci].append(pi)

    go_adj = build_normalized_adjacency(num_terms, sub_edge_pairs)
    topo_bottom_up = topological_bottom_up(selected_terms, direct_parents)

    ia_weights = np.array([ia_lookup.get(t, 0.0) for t in selected_terms], dtype=np.float32)
    term_freqs_arr = np.array([term_freq[t] for t in selected_terms], dtype=np.float32)
    aspect_codes = np.array(
        [{"P": 0, "F": 1, "C": 2}[go_nodes[t]["aspect"]] for t in selected_terms],
        dtype=np.int64,
    )
    in_deg = np.zeros(num_terms, dtype=np.float32)
    out_deg = np.zeros(num_terms, dtype=np.float32)
    for ci, pi in sub_edge_pairs:
        out_deg[ci] += 1.0
        in_deg[pi] += 1.0

    go_node_features = np.zeros((num_terms, 7), dtype=np.float32)
    go_node_features[np.arange(num_terms), aspect_codes] = 1.0
    go_node_features[:, 3] = np.log1p(ia_weights)
    go_node_features[:, 4] = np.log1p(term_freqs_arr) / 10.0
    go_node_features[:, 5] = np.log1p(in_deg) / 5.0
    go_node_features[:, 6] = np.log1p(out_deg) / 5.0

    unique_train_taxa = sorted(set(t for t in train_taxons if t >= 0))
    taxon_to_idx = {str(t): i + 1 for i, t in enumerate(unique_train_taxa)}
    train_taxon_idx = np.array([taxon_to_idx.get(str(t), 0) for t in train_taxons], dtype=np.int64)
    test_taxon_idx = np.array([taxon_to_idx.get(str(t), 0) for t in test_taxons], dtype=np.int64)

    print("[6/7] Generating 5-fold stratified CV splits...")
    n_folds = int(prep_cfg.get("n_folds", 5))
    seed = int(config.get("seed", 42))

    p_mask = aspect_codes == 0
    f_mask = aspect_codes == 1
    c_mask = aspect_codes == 2
    has_p = (np.asarray(y_train[:, p_mask].sum(axis=1)).ravel() > 0).astype(int)
    has_f = (np.asarray(y_train[:, f_mask].sum(axis=1)).ravel() > 0).astype(int)
    has_c = (np.asarray(y_train[:, c_mask].sum(axis=1)).ravel() > 0).astype(int)
    ann_cnt = np.asarray(y_train.sum(axis=1)).ravel()
    cnt_bin = np.clip(np.digitize(ann_cnt, bins=[5, 15, 35, 70]), 0, 4)
    strat_key = (has_p * 4 + has_f * 2 + has_c) * 10 + cnt_bin

    key_counts = Counter(strat_key.tolist())
    strat_key = np.array([k if key_counts[k] >= n_folds else -1 for k in strat_key], dtype=np.int64)

    folds = np.zeros(len(train_ids), dtype=np.int64)
    if prep_cfg.get("homology_aware_cv", True):
        # Group near-identical / close-homolog sequences via representative 5-mer signature
        def _seq_cluster_sig(s: str) -> str:
            if len(s) < 15:
                return s
            mid = len(s) // 2
            return f"{len(s)//16}:{s[:6]}:{s[mid-3:mid+3]}:{s[-6:]}"

        groups = np.array([_seq_cluster_sig(s) for s in train_seqs])
        sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        for fold_id, (_, val_idx) in enumerate(sgkf.split(np.zeros(len(train_ids)), strat_key, groups)):
            folds[val_idx] = fold_id
    else:
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        for fold_id, (_, val_idx) in enumerate(skf.split(np.zeros(len(train_ids)), strat_key)):
            folds[val_idx] = fold_id

    print("[7/7] Saving processed artifacts to", out_dir)
    sparse.save_npz(out_dir / "y_train.npz", y_train)
    sparse.save_npz(out_dir / "go_adj.npz", go_adj)
    np.save(out_dir / "go_node_features.npy", go_node_features)
    np.save(out_dir / "ia_weights.npy", ia_weights)
    np.save(out_dir / "aspect_codes.npy", aspect_codes)
    np.save(out_dir / "term_freqs.npy", term_freqs_arr)
    np.save(out_dir / "train_taxon_idx.npy", train_taxon_idx)
    np.save(out_dir / "test_taxon_idx.npy", test_taxon_idx)
    np.save(out_dir / "folds.npy", folds)

    pd.DataFrame({
        "EntryID": train_ids,
        "TaxonID": train_taxons,
        "taxon_idx": train_taxon_idx,
        "seq_len": [len(s) for s in train_seqs],
        "fold": folds,
        "num_labels": ann_cnt,
    }).to_csv(out_dir / "train_metadata.csv", index=False)

    pd.DataFrame({
        "EntryID": test_ids,
        "TaxonID": test_taxons,
        "taxon_idx": test_taxon_idx,
        "seq_len": [len(s) for s in test_seqs],
    }).to_csv(out_dir / "test_metadata.csv", index=False)

    vocab_payload = {
        "terms": selected_terms,
        "term_names": [go_nodes[t]["name"] for t in selected_terms],
        "term_aspects": [go_nodes[t]["aspect"] for t in selected_terms],
        "taxon_to_idx": taxon_to_idx,
        "num_taxa_with_unk": len(taxon_to_idx) + 1,
        "topo_bottom_up": topo_bottom_up,
        "parent_index_list": parent_index_list,
    }
    (out_dir / "vocabs_and_graph.json").write_text(json.dumps(vocab_payload))

    train_lens = np.array([len(s) for s in train_seqs])
    test_lens = np.array([len(s) for s in test_seqs])
    summary = {
        "dataset": "CAFA-6 Protein Function Prediction",
        "train_proteins": len(train_ids),
        "test_proteins": len(test_ids),
        "train_test_overlap": len(set(train_ids) & set(test_ids)),
        "train_seq_len": {
            "min": int(train_lens.min()),
            "median": int(np.median(train_lens)),
            "p95": int(np.percentile(train_lens, 95)),
            "max": int(train_lens.max()),
            "gt_1022": int((train_lens > 1022).sum()),
        },
        "test_seq_len": {
            "min": int(test_lens.min()),
            "median": int(np.median(test_lens)),
            "p95": int(np.percentile(test_lens, 95)),
            "max": int(test_lens.max()),
            "gt_1022": int((test_lens > 1022).sum()),
        },
        "taxonomy": {
            "train_unique_taxa": len(unique_train_taxa),
            "test_unique_taxa": len(set(test_taxons)),
            "test_taxon_list_rows": int(len(test_tax_list_df)),
            "test_proteins_in_train_taxa_pct": round(100.0 * float((test_taxon_idx > 0).mean()), 2),
        },
        "go_ontology": {
            "active_nodes_in_obo": len(go_nodes),
            "clean_directed_edges_in_obo": len(go_edges),
            "raw_train_annotations": int(raw_term_count),
            "propagated_train_annotations_all": int(sum(len(s) for s in prot_terms)),
            "propagated_train_annotations_selected": int(y_train.nnz),
            "selected_target_terms": num_terms,
            "selected_by_aspect": aspect_term_counts,
            "selected_subgraph_edges": len(sub_edge_pairs),
            "label_density_pct": round(100.0 * y_train.nnz / (len(train_ids) * num_terms), 4),
            "propagate_ancestors": bool(prep_cfg.get("propagate_ancestors", True)),
            "min_term_freq": min_freq,
        },
        "cv_folds": {str(k): int(v) for k, v in sorted(Counter(folds.tolist()).items())},
    }
    (reports_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    print("Preprocessing completed successfully!")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess CAFA-6 dataset.")
    parser.add_argument("--config", default="configs/config.json", help="Path to config JSON.")
    parser.add_argument("--raw-dir", default=None, help="Extracted CAFA-6 raw directory.")
    parser.add_argument("--raw-zip", default=None, help="Path to CAFA-6 ZIP archive.")
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text())
    summary = run_preprocessing(config, raw_dir=args.raw_dir, raw_zip=args.raw_zip)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
