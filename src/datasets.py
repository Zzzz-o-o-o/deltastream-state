"""Datasets and controlled benchmarks for DeltaStream vs Transformer experiments.

Provides:
  1. Real English Text Byte-Level Language Modeling (downloads/caches TinyShakespeare or
     WikiText-2 style English corpus; falls back gracefully to deterministic local text if offline).
  2. Fair MQAR & Capacity-Saturated MQAR (kv = 8, 16, 32, 64, 128, 256 pairs):
     Directly tests where O(1) fixed-state DeltaStream saturates vs O(T) Transformer KV-cache!
  3. Long-Context Multi-Needle / Key-Value Retrieval (T = 1k..32k, N = 16..256 needles):
     Tests early-context factual retention after long distractor sequences.
"""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch


DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def ensure_real_text_corpus() -> Tuple[torch.Tensor, torch.Tensor, str]:
    """Download/cache a real English text corpus (TinyShakespeare ~1.1MB UTF-8 bytes)
    plus optional Gutenberg/WikiText prose so we have genuine natural language byte LM data.
    Returns (train_bytes, val_bytes, source_name) as 1D torch.long tensors with values in [0..255].
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    corpus_path = DATA_DIR / "english_corpus.txt"

    if not corpus_path.exists() or corpus_path.stat().st_size < 100_000:
        urls = [
            (
                "TinyShakespeare",
                "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
            ),
            (
                "Gutenberg-Alice",
                "https://www.gutenberg.org/files/11/11-0.txt",
            ),
            (
                "Gutenberg-PridePrejudice",
                "https://www.gutenberg.org/files/1342/1342-0.txt",
            ),
        ]
        chunks: List[str] = []
        used: List[str] = []
        for name, url in urls:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    text = resp.read().decode("utf-8", errors="ignore")
                    if len(text) > 50_000:
                        chunks.append(text)
                        used.append(name)
            except Exception:
                continue

        if chunks:
            full_text = "\n\n".join(chunks)
            corpus_path.write_text(full_text, encoding="utf-8")
            (DATA_DIR / "source.txt").write_text("+".join(used), encoding="utf-8")
        else:
            # Deterministic rich fallback using local repository markdown text if offline
            fallback_parts = []
            root = DATA_DIR.parent
            for p in [
                root / "README.md",
                root / "results" / "experiment_report.md",
            ]:
                if p.exists():
                    fallback_parts.append(p.read_text(encoding="utf-8", errors="ignore"))
            full_text = ("\n\n".join(fallback_parts)) * 12
            corpus_path.write_text(full_text, encoding="utf-8")
            (DATA_DIR / "source.txt").write_text("local_fallback", encoding="utf-8")

    raw_bytes = corpus_path.read_bytes()
    source_name = (
        (DATA_DIR / "source.txt").read_text(encoding="utf-8").strip()
        if (DATA_DIR / "source.txt").exists()
        else "cached_english"
    )
    arr = torch.tensor(list(raw_bytes), dtype=torch.long)
    split = int(len(arr) * 0.9)
    return arr[:split], arr[split:], source_name


def sample_lm_batch(
    data: torch.Tensor,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample (x, y) byte-LM batch of shape (B, T)."""
    max_start = len(data) - seq_len - 1
    starts = torch.randint(0, max_start, (batch_size,), generator=generator)
    x = torch.stack([data[s : s + seq_len] for s in starts]).to(device)
    y = torch.stack([data[s + 1 : s + seq_len + 1] for s in starts]).to(device)
    return x, y


# ---------------------------------------------------------------------------
# MQAR & Capacity-Saturated Multi-Query Associative Recall
# ---------------------------------------------------------------------------
# Token layout (matching Arora et al. Zoology / DeltaStream Section 4.3):
#   - 0: PAD / distractor base
#   - 1 .. n_distractors: distractor tokens
#   - key_offset .. key_offset + n_keys - 1: unique key tokens
#   - val_offset .. val_offset + n_vals - 1: value tokens
#   - QUERY_SEP token marks start of recall queries (optional, keys themselves act as queries!)
# Sequence structure:
#   [k_1, v_1, k_2, v_2, ..., k_M, v_M, <D distractors>, q_1, v(q_1), q_2, v(q_2), ...]
# Wait: standard MQAR queries only test the value token predicted immediately after each query key!
# Loss and accuracy are computed ONLY at the query-answer positions (immediately after each query key).


class MQARGenerator:
    """Configurable MQAR generator supporting standard (kv=16, T=96) and saturated (kv=64..256, T=1k..8k)."""

    def __init__(
        self,
        n_keys: int = 256,
        n_vals: int = 256,
        n_distractors: int = 64,
    ):
        self.n_keys = n_keys
        self.n_vals = n_vals
        self.n_distractors = n_distractors
        # Reserve 0 = PAD, 1 = QUERY_MARKER
        self.pad_id = 0
        self.query_marker_id = 1
        self.dist_start = 2
        self.key_start = self.dist_start + n_distractors
        self.val_start = self.key_start + n_keys
        self.vocab_size = self.val_start + n_vals

    def sample_batch(
        self,
        batch_size: int,
        num_kv: int,
        num_queries: Optional[int] = None,
        distractor_len: int = 32,
        device: torch.device = torch.device("cpu"),
        generator: Optional[torch.Generator] = None,
        query_early_only: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate MQAR batch:
        Returns:
          x: (B, T) input token ids
          y: (B, T) target token ids (-100 at non-query positions)
          query_mask: (B, T) boolean mask where accuracy is evaluated
        """
        assert num_kv <= self.n_keys, f"num_kv={num_kv} exceeds n_keys={self.n_keys}"
        if num_queries is None:
            num_queries = min(num_kv, 32)
        # Clean leak-free MQAR: [k_0, v_0, ..., k_{M-1}, v_{M-1}, <distractors>, QUERY_MARKER, q_0, q_1, ..., q_{Q-1}]
        seq_len = 2 * num_kv + distractor_len + 1 + num_queries

        x = torch.full((batch_size, seq_len), self.pad_id, dtype=torch.long)
        y = torch.full((batch_size, seq_len), -100, dtype=torch.long)
        q_mask = torch.zeros((batch_size, seq_len), dtype=torch.bool)

        for b in range(batch_size):
            # Sample unique keys and random values
            perm_k = torch.randperm(self.n_keys, generator=generator)[:num_kv] + self.key_start
            vals = torch.randint(0, self.n_vals, (num_kv,), generator=generator) + self.val_start

            # Interleave [k_0, v_0, k_1, v_1, ..., k_{M-1}, v_{M-1}]
            x[b, 0 : 2 * num_kv : 2] = perm_k
            x[b, 1 : 2 * num_kv : 2] = vals
            pos = 2 * num_kv

            # Distractors
            if distractor_len > 0:
                dists = torch.randint(0, self.n_distractors, (distractor_len,), generator=generator) + self.dist_start
                x[b, pos : pos + distractor_len] = dists
                pos += distractor_len

            # Query phase marker
            x[b, pos] = self.query_marker_id
            pos += 1

            # Choose which KV pairs to query (NO answer tokens leaked in x!)
            if query_early_only:
                pool = min(num_kv, max(num_queries, num_kv // 2))
                q_indices = torch.randperm(pool, generator=generator)[:num_queries]
            else:
                q_indices = torch.randperm(num_kv, generator=generator)[:num_queries]

            for qi in q_indices:
                x[b, pos] = perm_k[qi]
                y[b, pos] = vals[qi]
                q_mask[b, pos] = True
                pos += 1

        return x.to(device), y.to(device), q_mask.to(device)
