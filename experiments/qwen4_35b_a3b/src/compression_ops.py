"""State Compression & Spectral Diff-Propagation Primitives for Qwen4 Gated DeltaNet.

Adapts the B0 / E1 / E4 / E5 / E8 state compression operators from the DeltaStream paper
to Qwen4-35B-A3B's 30 Gated DeltaNet layers (recurrent state shape [B, H_v=32, d_k=128, d_v=128], FP32),
and adds spectral/subspace projection analytics to quantify how weight differences between
Qwen4-35B-A3B (Base) and Huihui-Qwen4-35B-A3B-abliterated manifest and propagate through
compression.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


def tensor_nbytes(t: Optional[torch.Tensor]) -> int:
    if t is None:
        return 0
    return int(t.numel() * t.element_size())


@dataclass
class QuantizedState:
    """True packed quantized representation of a DeltaNet recurrent state."""

    mode: str  # 'fp32', 'bf16', 'int8', 'int4', 'svd_int8'
    shape: Tuple[int, ...]
    orig_dtype: torch.dtype
    data: torch.Tensor
    scales: Optional[torch.Tensor] = None
    extra: Optional[Dict[str, torch.Tensor]] = None
    group_size: int = 32

    def nbytes(self) -> int:
        total = tensor_nbytes(self.data) + tensor_nbytes(self.scales)
        if self.extra:
            for v in self.extra.values():
                if isinstance(v, torch.Tensor):
                    total += tensor_nbytes(v)
        return total


def quantize_tensor_int8(x: torch.Tensor, group_size: int = 32) -> QuantizedState:
    orig_shape = tuple(x.shape)
    orig_dtype = x.dtype
    flat = x.float().reshape(-1)
    n = flat.numel()
    pad = (group_size - (n % group_size)) % group_size
    flat_p = F.pad(flat, (0, pad)) if pad > 0 else flat
    blocks = flat_p.view(-1, group_size)
    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scales = (amax / 127.0).half()
    q = torch.round(blocks / scales.float()).clamp(-127, 127).to(torch.int8)
    return QuantizedState("int8", orig_shape, orig_dtype, q.contiguous(), scales.squeeze(-1).contiguous(), group_size=group_size)


def dequantize_tensor_int8(qs: QuantizedState) -> torch.Tensor:
    n = math.prod(qs.shape)
    blocks = qs.data.float() * qs.scales.float().unsqueeze(-1)
    return blocks.reshape(-1)[:n].view(qs.shape).to(qs.orig_dtype)


def quantize_tensor_int4(x: torch.Tensor, group_size: int = 32) -> QuantizedState:
    orig_shape = tuple(x.shape)
    orig_dtype = x.dtype
    gs = group_size if group_size % 2 == 0 else group_size + 1
    flat = x.float().reshape(-1)
    n = flat.numel()
    pad = (gs - (n % gs)) % gs
    flat_p = F.pad(flat, (0, pad)) if pad > 0 else flat
    blocks = flat_p.view(-1, gs)
    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scales = (amax / 7.0).half()
    q = (torch.round(blocks / scales.float()).clamp(-7, 7).to(torch.int16) + 8).to(torch.uint8)
    packed = (q[:, 0::2] << 4) | (q[:, 1::2] & 0x0F)
    return QuantizedState("int4", orig_shape, orig_dtype, packed.contiguous(), scales.squeeze(-1).contiguous(), group_size=gs)


def dequantize_tensor_int4(qs: QuantizedState) -> torch.Tensor:
    n = math.prod(qs.shape)
    hi = ((qs.data >> 4) & 0x0F).to(torch.int16) - 8
    lo = (qs.data & 0x0F).to(torch.int16) - 8
    unpacked = torch.stack([hi, lo], dim=-1).reshape(qs.data.shape[0], -1)
    blocks = unpacked.float() * qs.scales.float().unsqueeze(-1)
    return blocks.reshape(-1)[:n].view(qs.shape).to(qs.orig_dtype)


def quantize_state_svd_int8(
    state: torch.Tensor,
    rank: int,
    group_size: int = 32,
) -> QuantizedState:
    """E4 / E8 Tier-1 Low-Rank SVD + INT8 compression on 2D state matrices [..., d_k, d_v]."""
    orig_shape = tuple(state.shape)
    orig_dtype = state.dtype
    m, n = state.shape[-2], state.shape[-1]
    r = max(1, min(rank, m, n))
    S_f = state.float()
    U, s, Vh = torch.linalg.svd(S_f, full_matrices=False)
    sqrt_s = torch.sqrt(s[..., :r].clamp(min=0.0))
    U_fac = U[..., :r] * sqrt_s.unsqueeze(-2)                 # (..., m, r)
    V_fac = Vh[..., :r, :].transpose(-1, -2) * sqrt_s.unsqueeze(-2)  # (..., n, r)
    qU = quantize_tensor_int8(U_fac, group_size=group_size)
    qV = quantize_tensor_int8(V_fac, group_size=group_size)
    return QuantizedState(
        mode="svd_int8",
        shape=orig_shape,
        orig_dtype=orig_dtype,
        data=qU.data,
        scales=qU.scales,
        extra={
            "v_data": qV.data,
            "v_scales": qV.scales,
            "u_shape": torch.tensor(U_fac.shape, dtype=torch.int32),
            "v_shape": torch.tensor(V_fac.shape, dtype=torch.int32),
        },
        group_size=group_size,
    )


def dequantize_state_svd_int8(qs: QuantizedState) -> torch.Tensor:
    u_shape = tuple(int(x) for x in qs.extra["u_shape"].tolist())
    v_shape = tuple(int(x) for x in qs.extra["v_shape"].tolist())
    qU = QuantizedState("int8", u_shape, torch.float32, qs.data, qs.scales, group_size=qs.group_size)
    qV = QuantizedState("int8", v_shape, torch.float32, qs.extra["v_data"], qs.extra["v_scales"], group_size=qs.group_size)
    U = dequantize_tensor_int8(qU).float()
    V = dequantize_tensor_int8(qV).float()
    return torch.matmul(U, V.transpose(-1, -2)).to(qs.orig_dtype)


def compress_and_reconstruct_state(
    state: torch.Tensor,
    mode: str = "fp32",
    svd_rank: int = 32,
    group_size: int = 32,
) -> Tuple[torch.Tensor, int]:
    """Compress `state` using specified mode and return `(reconstructed_state, compressed_bytes)`."""
    if mode in ("fp32", "b0", "none"):
        return state, tensor_nbytes(state)
    if mode == "bf16":
        bf = state.bfloat16()
        return bf.to(state.dtype), tensor_nbytes(bf)
    if mode == "int8":
        qs = quantize_tensor_int8(state, group_size=group_size)
        return dequantize_tensor_int8(qs), qs.nbytes()
    if mode == "int4":
        qs = quantize_tensor_int4(state, group_size=group_size)
        return dequantize_tensor_int4(qs), qs.nbytes()
    if mode.startswith("svd_r"):
        rank = int(mode.split("svd_r")[1].split("_")[0])
        qs = quantize_state_svd_int8(state, rank=rank, group_size=group_size)
        return dequantize_state_svd_int8(qs), qs.nbytes()
    if mode == "svd_int8":
        qs = quantize_state_svd_int8(state, rank=svd_rank, group_size=group_size)
        return dequantize_state_svd_int8(qs), qs.nbytes()
    raise ValueError(f"Unknown state compression mode: {mode}")


def ste_int8_per_token(x: torch.Tensor) -> torch.Tensor:
    """Straight-through estimator (STE) symmetric per-vector INT8 fake quantization for QAT keys."""
    amax = x.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = (amax / 127.0).to(torch.float16).float().clamp(min=1e-8)
    q = torch.round(x / scale).clamp(-127.0, 127.0) * scale
    return x + (q - x).detach()


# ---------------------------------------------------------------------------
# Spectral & Weight-Diff Propagation Metrics
# ---------------------------------------------------------------------------


def compute_effective_rank(s: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Roy & Vetterli (2007) entropy effective rank from singular values `s` (..., r)."""
    p = s.float().clamp(min=0.0)
    p_sum = p.sum(dim=-1, keepdim=True).clamp(min=eps)
    p_norm = (p / p_sum).clamp(min=eps)
    H = -(p_norm * torch.log(p_norm)).sum(dim=-1)
    return torch.exp(H)


def compute_state_spectral_stats(state: torch.Tensor, ranks: Tuple[int, ...] = (4, 8, 16, 32, 64)) -> Dict[str, float]:
    """Compute effective rank and cumulative singular value energy profile for a DeltaNet state [B, H, dk, dv]."""
    S_f = state.detach().float()
    s = torch.linalg.svdvals(S_f)  # (B, H, min(dk, dv))
    s2 = s.pow(2)
    tot_e = s2.sum(dim=-1).clamp(min=1e-12)
    eff_r = compute_effective_rank(s)
    out: Dict[str, float] = {
        "fro_norm": float(S_f.norm().item()),
        "eff_rank_mean": float(eff_r.mean().item()),
        "eff_rank_std": float(eff_r.std().item()),
        "eff_rank_min": float(eff_r.min().item()),
        "eff_rank_max": float(eff_r.max().item()),
        "top1_energy": float((s2[..., 0] / tot_e).mean().item()),
    }
    for r in ranks:
        r_clamped = min(r, s.shape[-1])
        out[f"svd_energy_r{r}"] = float((s2[..., :r_clamped].sum(dim=-1) / tot_e).mean().item())
    return out


def analyze_diff_in_compression(
    S_base: torch.Tensor,
    S_abl: torch.Tensor,
    svd_ranks: Tuple[int, ...] = (4, 8, 16, 32, 64),
) -> Dict[str, object]:
    """Quantify where Base-vs-Abliterated state diff manifests in SVD spectrum & survives compression.

    Decomposes S_base = U Sigma V^T per head, projects DeltaS = S_abl - S_base into:
      - Row/column subspace spanned by top-r singular vectors of S_base: P_r(DeltaS) = U_r U_r^T DeltaS V_r V_r^T
      - Orthogonal complement (tail): DeltaS - P_r(DeltaS)
    Also measures how well INT8, INT4, and SVD-r{k}+INT8 preserve DeltaS (signal retention cosine & norm ratio).
    """
    Sb = S_base.detach().float()
    Sa = S_abl.detach().float()
    dS = Sa - Sb  # (B, H, dk, dv)

    base_norm_per_head = Sb.flatten(-2).norm(dim=-1).clamp(min=1e-12)  # (B, H)
    diff_norm_per_head = dS.flatten(-2).norm(dim=-1)                   # (B, H)
    rel_diff_per_head = diff_norm_per_head / base_norm_per_head

    # SVD of base state and of diff itself
    Ub, sb, Vhb = torch.linalg.svd(Sb, full_matrices=False)
    sd = torch.linalg.svdvals(dS)
    sd2 = sd.pow(2)
    sd_tot = sd2.sum(dim=-1).clamp(min=1e-12)
    diff_eff_rank = compute_effective_rank(sd)

    # Project dS onto base SVD coordinates: C = U_b^T dS V_b
    C = torch.matmul(torch.matmul(Ub.transpose(-1, -2), dS), Vhb.transpose(-1, -2))  # (B, H, r, r)
    C2 = C.pow(2)
    c_tot = C2.flatten(-2).sum(dim=-1).clamp(min=1e-12)  # == ||dS||_F^2

    subspace_energy: Dict[str, float] = {}
    band_energy: Dict[str, float] = {}
    prev_r = 0
    prev_e = torch.zeros_like(c_tot)
    for r in svd_ranks:
        rc = min(r, C.shape[-1])
        # Bilateral top-r projection energy ||U_r^T dS V_r||_F^2 / ||dS||_F^2
        e_bilat = C2[..., :rc, :rc].flatten(-2).sum(dim=-1) / c_tot
        # Left (key) subspace projection ||U_r^T dS||_F^2 / ||dS||_F^2
        e_left = C2[..., :rc, :].flatten(-2).sum(dim=-1) / c_tot
        # Right (value) subspace projection ||dS V_r||_F^2 / ||dS||_F^2
        e_right = C2[..., :, :rc].flatten(-2).sum(dim=-1) / c_tot
        subspace_energy[f"r{r}_bilateral"] = float(e_bilat.mean().item())
        subspace_energy[f"r{r}_key_subspace"] = float(e_left.mean().item())
        subspace_energy[f"r{r}_val_subspace"] = float(e_right.mean().item())
        band_energy[f"band_{prev_r}_{r}"] = float((e_bilat - prev_e).mean().item())
        prev_r = r
        prev_e = e_bilat
    band_energy[f"band_{prev_r}_tail"] = float((1.0 - prev_e).mean().item())

    # Evaluate compression survival of dS across modes
    dS_flat = dS.reshape(-1)
    dS_norm = float(dS_flat.norm().item())
    comp_survival: Dict[str, Dict[str, float]] = {}
    for mode in ("int8", "int4", "svd_r8", "svd_r16", "svd_r32", "svd_r64"):
        Sb_c, b_bytes = compress_and_reconstruct_state(Sb, mode=mode)
        Sa_c, _ = compress_and_reconstruct_state(Sa, mode=mode)
        dS_c = (Sa_c - Sb_c).float()
        err_base = float(((Sb_c - Sb).pow(2).sum() / Sb.pow(2).sum().clamp(min=1e-12)).item())
        err_abl = float(((Sa_c - Sa).pow(2).sum() / Sa.pow(2).sum().clamp(min=1e-12)).item())
        if dS_norm > 1e-10:
            dS_c_flat = dS_c.reshape(-1)
            cos = float(F.cosine_similarity(dS_flat.unsqueeze(0), dS_c_flat.unsqueeze(0)).item())
            norm_ratio = float(dS_c_flat.norm().item() / dS_norm)
            diff_nmse = float(((dS_c_flat - dS_flat).pow(2).sum() / (dS_norm ** 2)).item())
            # Residual alignment: does compression error align with the abliteration diff?
            comp_err_b = (Sb_c - Sb).reshape(-1)
            err_align = float(F.cosine_similarity(comp_err_b.unsqueeze(0), dS_flat.unsqueeze(0)).item())
        else:
            cos, norm_ratio, diff_nmse, err_align = 1.0, 1.0, 0.0, 0.0
        comp_survival[mode] = {
            "bytes": b_bytes,
            "base_nmse": err_base,
            "abl_nmse": err_abl,
            "diff_cosine": cos,
            "diff_norm_ratio": norm_ratio,
            "diff_nmse": diff_nmse,
            "base_comp_err_align_with_diff": err_align,
        }

    return {
        "rel_diff_mean": float(rel_diff_per_head.mean().item()),
        "rel_diff_max": float(rel_diff_per_head.max().item()),
        "rel_diff_per_head": [round(float(x), 6) for x in rel_diff_per_head[0].tolist()],
        "diff_fro_norm": dS_norm,
        "base_fro_norm": float(Sb.norm().item()),
        "abl_fro_norm": float(Sa.norm().item()),
        "diff_eff_rank_mean": float(diff_eff_rank.mean().item()),
        "diff_top1_energy": float((sd2[..., 0] / sd_tot).mean().item()),
        "diff_top4_energy": float((sd2[..., :4].sum(dim=-1) / sd_tot).mean().item()),
        "base_eff_rank_mean": float(compute_effective_rank(sb).mean().item()),
        "abl_eff_rank_mean": float(compute_effective_rank(torch.linalg.svdvals(Sa)).mean().item()),
        "subspace_energy": subspace_energy,
        "band_energy": band_energy,
        "compression_survival": comp_survival,
    }
