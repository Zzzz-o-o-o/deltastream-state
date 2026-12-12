"""Comprehensive Evaluation Metrics Suite for DeltaStream State Compression & Retention.

Measures all four metric categories:
  A. Memory: state_bytes, peak_vram, persistent_vram, temp_vram, system_ram, pcie_transfer, CR, vram_reduction
  B. Speed: prefill_tps, decode_tps, update_latency, compression_latency, reconstruction_latency, e2e_latency
  C. State fidelity: NMSE, Cosine Similarity, Max Absolute Error, Relative L2 Error, State Drift
  D. LLM inference quality: KL Divergence D_KL(P_base || P_comp), Top-1 Agreement, Top-5 Agreement,
     Perplexity, BPC, Task Accuracy (Greedy + Sampling)
"""

from __future__ import annotations

import csv
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .deltastream import (
    AnchorVaultState,
    DeltaFlowState,
    DeltaStreamState,
    SynapseCoreState,
)


def extract_primary_state_vector(state: DeltaStreamState) -> torch.Tensor:
    """Flatten all primary recurrent states (DF.S, SC.W, AV.K_s/V_s) into a single FP32 vector."""
    parts = []
    for ltype, st in zip(state.layer_types, state.layers):
        if ltype == "DF":
            parts.append(st.S.float().reshape(-1))
        elif ltype == "SC":
            parts.append(st.W.float().reshape(-1))
        elif ltype == "AV":
            parts.append(st.K_s.float().reshape(-1))
            parts.append(st.V_s.float().reshape(-1))
    return torch.cat(parts, dim=0)


def compute_state_fidelity(
    base_state: DeltaStreamState,
    comp_state: DeltaStreamState,
    eps: float = 1e-12,
) -> Dict[str, float]:
    """Compute NMSE, Cosine Similarity, Max Abs Error, Relative L2 Error (overall and per-tier)."""
    v_base = extract_primary_state_vector(base_state)
    v_comp = extract_primary_state_vector(comp_state)

    diff = v_base - v_comp
    diff_sq = float(diff.pow(2).sum().item())
    base_sq = float(v_base.pow(2).sum().item())
    nmse = diff_sq / (base_sq + eps)
    rel_l2 = math.sqrt(diff_sq) / (math.sqrt(base_sq) + eps)
    max_abs = float(diff.abs().max().item()) if diff.numel() > 0 else 0.0
    cos = float(
        F.cosine_similarity(v_base.unsqueeze(0), v_comp.unsqueeze(0), eps=1e-12).item()
    ) if base_sq > eps else 1.0

    # Per-tier NMSE breakdown
    tier_metrics: Dict[str, float] = {}
    for tier in ("DF", "SC", "AV"):
        b_parts, c_parts = [], []
        for lt, sb, sc in zip(base_state.layer_types, base_state.layers, comp_state.layers):
            if lt != tier:
                continue
            if lt == "DF":
                b_parts.append(sb.S.float().reshape(-1))
                c_parts.append(sc.S.float().reshape(-1))
            elif lt == "SC":
                b_parts.append(sb.W.float().reshape(-1))
                c_parts.append(sc.W.float().reshape(-1))
            elif lt == "AV":
                b_parts.append(sb.K_s.float().reshape(-1))
                b_parts.append(sb.V_s.float().reshape(-1))
                c_parts.append(sc.K_s.float().reshape(-1))
                c_parts.append(sc.V_s.float().reshape(-1))
        if b_parts:
            tb = torch.cat(b_parts)
            tc = torch.cat(c_parts)
            d2 = float((tb - tc).pow(2).sum().item())
            b2 = float(tb.pow(2).sum().item())
            tier_metrics[f"nmse_{tier}"] = d2 / (b2 + eps)
            tier_metrics[f"cos_{tier}"] = (
                float(F.cosine_similarity(tb.unsqueeze(0), tc.unsqueeze(0), eps=1e-12).item())
                if b2 > eps
                else 1.0
            )

    return {
        "nmse": nmse,
        "cosine_similarity": cos,
        "max_abs_error": max_abs,
        "relative_l2_error": rel_l2,
        **tier_metrics,
    }


def compute_logits_quality(
    base_logits: torch.Tensor,
    comp_logits: torch.Tensor,
    targets: Optional[torch.Tensor] = None,
    temperature: float = 1.0,
    top_k: int = 5,
) -> Dict[str, float]:
    """Compute D_KL(P_base || P_comp), Top-1 Agreement, Top-k Agreement, Perplexity, BPC.
    base_logits, comp_logits: (..., V).
    """
    lb = (base_logits.float() / temperature).reshape(-1, base_logits.shape[-1])
    lc = (comp_logits.float() / temperature).reshape(-1, comp_logits.shape[-1])

    log_pb = F.log_softmax(lb, dim=-1)
    log_pc = F.log_softmax(lc, dim=-1)
    pb = log_pb.exp()

    # D_KL(P_base || P_comp) = sum_v P_base(v) * (log P_base(v) - log P_comp(v))
    kld_per_tok = (pb * (log_pb - log_pc)).sum(dim=-1).clamp(min=0.0)
    kld = float(kld_per_tok.mean().item())

    top1_b = lb.argmax(dim=-1)
    top1_c = lc.argmax(dim=-1)
    top1_agree = float((top1_b == top1_c).float().mean().item())

    k_eff = min(top_k, lb.shape[-1])
    topk_b = torch.topk(lb, k_eff, dim=-1).indices
    topk_c = torch.topk(lc, k_eff, dim=-1).indices
    # Fraction of top-k set overlap
    matches = (topk_b.unsqueeze(-1) == topk_c.unsqueeze(-2)).any(dim=-1).float().mean()
    topk_agree = float(matches.item())

    out = {
        "kl_divergence": kld,
        "top1_agreement": top1_agree,
        f"top{k_eff}_agreement": topk_agree,
    }

    if targets is not None:
        tgt = targets.reshape(-1)
        valid = tgt != -100
        if valid.any():
            ce_base = float(F.cross_entropy(lb[valid], tgt[valid]).item())
            ce_comp = float(F.cross_entropy(lc[valid], tgt[valid]).item())
            out["ce_base"] = ce_base
            out["ce_comp"] = ce_comp
            out["perplexity_base"] = math.exp(min(ce_base, 20.0))
            out["perplexity_comp"] = math.exp(min(ce_comp, 20.0))
            out["bpc_base"] = ce_base / math.log(2.0)
            out["bpc_comp"] = ce_comp / math.log(2.0)
            out["task_accuracy"] = float((top1_c[valid] == tgt[valid]).float().mean().item())
            out["task_accuracy_base"] = float((top1_b[valid] == tgt[valid]).float().mean().item())

    return out


@dataclass
class ExperimentRow:
    """Standard CSV record schema for state compression & context-retention benchmarks."""

    phase: str
    method: str
    precision: str
    context_length: int
    state_bytes: int
    persistent_vram: int
    temp_vram: int
    peak_vram: int
    system_ram: int
    pcie_transfer: int
    compression_ratio: float
    vram_reduction: float
    prefill_tps: float
    decode_tps: float
    update_latency_ms: float
    compression_latency_ms: float
    reconstruction_latency_ms: float
    nmse: float
    cosine_similarity: float
    max_abs_error: float
    relative_l2_error: float
    kl_divergence: float
    top1_agreement: float
    top5_agreement: float
    perplexity: float
    bpc: float
    task_accuracy: float
    notes: str = ""


def write_results_csv(rows: List[ExperimentRow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(asdict(rows[0]).keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(asdict(r))
