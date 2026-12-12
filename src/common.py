"""Common building blocks, configuration dataclasses, and GPU profiling helpers."""

from __future__ import annotations

import math
import os
import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class RMSNorm(nn.Module):
    """FP32-safe RMSNorm used in Sandwich RMSNorm residual blocks."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f32 = x.float()
        rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = x_f32 * rms * self.weight.float()
        return out.to(orig_dtype)


class SwiGLU(nn.Module):
    """SwiGLU feed-forward network matching the DeltaStream paper."""

    def __init__(self, d_model: int, d_ff: Optional[int] = None, bias: bool = False):
        super().__init__()
        if d_ff is None:
            # Standard ~8/3 * d_model rounded to multiple of 64
            d_ff = int(math.ceil((8.0 / 3.0) * d_model / 64.0) * 64)
        self.d_ff = d_ff
        self.w1 = nn.Linear(d_model, d_ff, bias=bias)
        self.w3 = nn.Linear(d_model, d_ff, bias=bias)
        self.w2 = nn.Linear(d_ff, d_model, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


def build_rope_cache(
    seq_len: int,
    head_dim: int,
    base: float = 10000.0,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build cosine and sine tables for Rotary Position Embeddings."""
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # (T, half)
    cos = freqs.cos().to(dtype)
    sin = freqs.sin().to(dtype)
    return cos, sin


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply RoPE to tensor of shape (B, H, T, D) where cos/sin have shape (T, D//2) or (1, 1, T, D//2)."""
    if cos.dim() == 2:
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


@dataclass
class ModelConfig:
    """Unified architecture configuration for DeltaStream and matched RoPE Transformer."""

    vocab_size: int = 256
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 4
    d_k: Optional[int] = None  # If None, defaults to d_model // n_heads (or asymmetric e.g. 32)
    d_v: Optional[int] = None  # If None, defaults to d_model // n_heads (or asymmetric e.g. 64)
    d_ff: Optional[int] = None
    d_emb: Optional[int] = None  # Optional factorized embedding dim (paper uses 256 for 64k vocab)
    # Layer pattern for DeltaStream: list of 'DF' (DeltaFlow), 'SC' (SynapseCore), 'AV' (AnchorVault)
    layer_types: Optional[List[str]] = None
    # DeltaFlow settings
    conv_kernel: int = 4
    wy_chunk_size: int = 32
    use_qaks: bool = True
    use_stateflow: bool = True
    # Co-trained Learnable DeltaFlow Archive Gate settings
    use_co_archive: bool = False
    co_archive_decoupled_qk: bool = False
    co_archive_topk: int = 8
    co_archive_min_lag: int = 4
    co_archive_max_entries: int = 8192
    # SynapseCore settings
    ttt_chunk_size: int = 16
    # AnchorVault settings
    n_slots: int = 64
    av_chunk_size: int = 16
    av_tau: float = 0.25
    av_lambda_occ: float = 1.0
    # Transformer settings
    n_kv_heads: Optional[int] = None  # For GQA; None means MHA (n_kv_heads == n_heads)
    rope_base: float = 10000.0
    max_seq_len: int = 131072
    tie_weights: bool = True
    dropout: float = 0.0
    use_post_norm: bool = True
    attn_qk_bias: bool = False

    def __post_init__(self) -> None:
        head_dim = self.d_model // self.n_heads
        if self.d_k is None:
            self.d_k = head_dim
        if self.d_v is None:
            self.d_v = head_dim
        if self.d_ff is None:
            self.d_ff = int(math.ceil((8.0 / 3.0) * self.d_model / 64.0) * 64)
        if self.n_kv_heads is None:
            self.n_kv_heads = self.n_heads
        if self.layer_types is None:
            self.layer_types = default_deltastream_pattern(self.n_layers)


def default_deltastream_pattern(n_layers: int) -> List[str]:
    """Default 3-tier complementary pattern (67-75% DeltaFlow + interleaved SC & AV)."""
    if n_layers <= 2:
        return ["DF"] * n_layers
    if n_layers == 3:
        return ["DF", "SC", "DF"]
    if n_layers == 4:
        # 2D + 1S + 1A (all 3 tiers present, matching Table 5)
        return ["DF", "SC", "DF", "AV"]
    if n_layers == 6:
        # 4D + 1S + 1A (66.7% DF)
        return ["DF", "DF", "SC", "DF", "AV", "DF"]
    if n_layers == 8:
        # 6D + 1S + 1A (75% DF, matching Table 6)
        return ["DF", "DF", "SC", "DF", "DF", "AV", "DF", "DF"]
    if n_layers == 12:
        # 8D + 2S + 2A (66.7% DF)
        return ["DF", "DF", "SC", "DF", "DF", "AV", "DF", "DF", "SC", "DF", "DF", "AV"]
    if n_layers == 16:
        # 12D + 2S + 2A (75% DF, matching Section 3 Full v3 128M)
        return [
            "DF", "DF", "DF", "SC",
            "DF", "DF", "DF", "AV",
            "DF", "DF", "DF", "SC",
            "DF", "DF", "DF", "AV",
        ]
    pattern = []
    for i in range(n_layers):
        r = i % 4
        if r == 3:
            pattern.append("SC" if (i // 4) % 2 == 0 else "AV")
        else:
            pattern.append("DF")
    return pattern


def tensor_nbytes(t: Optional[torch.Tensor]) -> int:
    if t is None:
        return 0
    return int(t.numel() * t.element_size())


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def model_weight_bytes(model: nn.Module) -> int:
    return sum(p.numel() * p.element_size() for p in model.parameters()) + sum(
        b.numel() * b.element_size() for b in model.buffers()
    )


def cuda_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def measure_cuda_vram() -> Dict[str, int]:
    if not torch.cuda.is_available():
        return {"allocated": 0, "reserved": 0, "peak_allocated": 0, "peak_reserved": 0}
    return {
        "allocated": int(torch.cuda.memory_allocated()),
        "reserved": int(torch.cuda.memory_reserved()),
        "peak_allocated": int(torch.cuda.max_memory_allocated()),
        "peak_reserved": int(torch.cuda.max_memory_reserved()),
    }


def reset_cuda_peak() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
