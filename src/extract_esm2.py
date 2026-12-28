"""ESM-2 (650M) Protein Sequence Embedding Extraction (with CPU k-mer fallback)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import numpy as np
try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(it, *args, **kwargs):
        return it

from src.preprocess import DataSource, parse_fasta

AA_LIST = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {a: i for i, a in enumerate(AA_LIST)}
_AA_LUT = np.full(256, -1, dtype=np.int32)
for _ch, _idx in AA_TO_IDX.items():
    _AA_LUT[ord(_ch)] = _idx


def extract_kmer_fallback(seqs: List[str], out_dim: int = 1280) -> np.ndarray:
    """Fast vectorized CPU-only deterministic sequence representation (AAC + dipeptide + hashed 3-mers)."""
    n = len(seqs)
    feats = np.zeros((n, out_dim), dtype=np.float32)
    n_tri_bins = out_dim - 424
    assert n_tri_bins > 0, "out_dim must be > 424"

    for i, seq in enumerate(tqdm(seqs, desc="Extracting k-mer features")):
        L = max(len(seq), 1)
        raw = np.frombuffer(seq.encode("ascii", errors="replace"), dtype=np.uint8)
        arr = _AA_LUT[raw]

        v1 = arr[arr >= 0]
        if v1.size > 0:
            feats[i, :20] = np.bincount(v1, minlength=20).astype(np.float32) / L

        if L >= 2:
            a2, b2 = arr[:-1], arr[1:]
            m2 = (a2 >= 0) & (b2 >= 0)
            if m2.any():
                idx2 = a2[m2] * 20 + b2[m2]
                feats[i, 20:420] = np.bincount(idx2, minlength=400).astype(np.float32) / (L - 1)

        if L >= 3:
            a3, b3, c3 = arr[:-2], arr[1:-1], arr[2:]
            m3 = (a3 >= 0) & (b3 >= 0) & (c3 >= 0)
            if m3.any():
                idx3 = (a3[m3] * 400 + b3[m3] * 20 + c3[m3]) % n_tri_bins
                feats[i, 420 : 420 + n_tri_bins] = (
                    np.bincount(idx3, minlength=n_tri_bins).astype(np.float32) / (L - 2)
                )

        feats[i, -4] = np.log1p(L) / 10.0
        feats[i, -3] = min(L, 1022) / 1022.0
        feats[i, -2] = float(L > 1022)
        feats[i, -1] = float(seq.count("X") + seq.count("U") + seq.count("B") + seq.count("Z")) / L

    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    feats /= np.maximum(norms, 1e-8)
    return feats


def chunk_sequence(seq: str, max_len: int = 1022, stride: int = 512) -> List[str]:
    """Split sequences longer than max_len into overlapping windows."""
    if len(seq) <= max_len:
        return [seq]
    chunks: List[str] = []
    start = 0
    while start < len(seq):
        end = min(start + max_len, len(seq))
        chunks.append(seq[start:end])
        if end == len(seq):
            break
        start += stride
    return chunks


def extract_esm2_embeddings(
    seqs: List[str],
    model_name: str = "facebook/esm2_t33_650M_UR50D",
    max_seq_len: int = 1022,
    window_stride: int = 512,
    batch_size: int = 16,
    fp16: bool = True,
) -> np.ndarray:
    """Extract mean-pooled last-hidden-state embeddings using pretrained ESM-2."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {model_name} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    dtype = torch.float16 if (fp16 and device.type == "cuda") else torch.float32
    try:
        model = AutoModel.from_pretrained(model_name, dtype=dtype).to(device)
    except TypeError:
        model = AutoModel.from_pretrained(model_name, torch_dtype=dtype).to(device)
    model.eval()

    embed_dim = int(model.config.hidden_size)
    window_seqs: List[str] = []
    window_owners: List[int] = []
    for idx, seq in enumerate(seqs):
        for chunk in chunk_sequence(seq, max_len=max_seq_len, stride=window_stride):
            window_seqs.append(chunk)
            window_owners.append(idx)

    order = sorted(range(len(window_seqs)), key=lambda i: len(window_seqs[i]))
    sum_emb = np.zeros((len(seqs), embed_dim), dtype=np.float32)
    counts = np.zeros(len(seqs), dtype=np.int32)

    with torch.inference_mode():
        for start in tqdm(range(0, len(order), batch_size), desc="ESM-2 inference"):
            batch_ids = order[start : start + batch_size]
            batch_texts = [window_seqs[i] for i in batch_ids]
            enc = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_seq_len + 2,
            ).to(device)

            outputs = model(**enc)
            hidden = outputs.last_hidden_state.float()
            attn_mask = enc["attention_mask"].clone()
            attn_mask[:, 0] = 0
            seq_lens = enc["attention_mask"].sum(dim=1)
            for b in range(hidden.size(0)):
                eos_pos = int(seq_lens[b].item()) - 1
                if eos_pos > 0:
                    attn_mask[b, eos_pos] = 0

            mask_f = attn_mask.unsqueeze(-1).float()
            pooled = (hidden * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
            pooled_np = pooled.cpu().numpy()

            for b, w_idx in enumerate(batch_ids):
                owner = window_owners[w_idx]
                sum_emb[owner] += pooled_np[b]
                counts[owner] += 1

    denom = np.maximum(counts[:, None], 1).astype(np.float32)
    np.divide(sum_emb, denom, out=sum_emb)
    return sum_emb.astype(np.float16) if fp16 else sum_emb


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract ESM-2 embeddings for CAFA-6.")
    parser.add_argument("--config", default="configs/config.json")
    parser.add_argument("--split", choices=["train", "test", "both"], default="both")
    parser.add_argument("--raw-dir", default=None)
    parser.add_argument("--raw-zip", default=None)
    parser.add_argument(
        "--fallback-kmer",
        action="store_true",
        help="Use fast CPU k-mer features instead of ESM-2 (for non-GPU runs/testing).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional protein limit for quick tests.")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    paths = cfg["paths"]
    esm_cfg = cfg["esm2"]
    emb_dir = Path(paths["embeddings_dir"])
    emb_dir.mkdir(parents=True, exist_ok=True)

    raw_dir = args.raw_dir or paths["raw_dir"]
    raw_zip = args.raw_zip or paths["raw_zip"]

    splits = ["train", "test"] if args.split == "both" else [args.split]
    with DataSource(raw_dir=raw_dir, raw_zip=raw_zip) as src:
        for split in splits:
            member = "Train/train_sequences.fasta" if split == "train" else "Test/testsuperset.fasta"
            _, seqs, _ = parse_fasta(src.open(member), is_train=(split == "train"))
            if args.limit is not None:
                seqs = seqs[: args.limit]

            out_path = emb_dir / f"{split}_embeddings.npy"
            if args.fallback_kmer:
                emb = extract_kmer_fallback(seqs, out_dim=int(esm_cfg["embedding_dim"]))
            else:
                emb = extract_esm2_embeddings(
                    seqs,
                    model_name=esm_cfg["model_name"],
                    max_seq_len=int(esm_cfg["max_seq_len"]),
                    window_stride=int(esm_cfg["window_stride"]),
                    batch_size=int(esm_cfg["batch_size"]),
                    fp16=bool(esm_cfg["fp16"]),
                )
            np.save(out_path, emb)
            meta_path = emb_dir / f"{split}_embeddings_meta.json"
            meta_path.write_text(
                json.dumps(
                    {
                        "encoder": "kmer" if args.fallback_kmer else "esm2",
                        "model_name": "kmer_1280" if args.fallback_kmer else esm_cfg["model_name"],
                        "num_proteins": int(emb.shape[0]),
                        "embedding_dim": int(emb.shape[1]),
                    },
                    indent=2,
                )
            )
            print(f"Saved {split} embeddings {emb.shape} ({emb.dtype}) -> {out_path}")


if __name__ == "__main__":
    main()
