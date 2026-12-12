"""Phase 0: Original DeltaStream State Anatomy & Statistical Profiling.

Directly implements Phase 0 State Structural Anatomy & VRAM Decomposition:
  1. Decomposes M_total = M_weights + M_state + M_activation + M_workspace across scales
     (Trained 2.5M model + 16M / 64M / 128M inference-scale geometries matching paper Table 3).
  2. Separately profiles DeltaFlow, SynapseCore, and AnchorVault:
     - Tensor shapes, dtypes, exact VRAM bytes, share of state & share of total VRAM.
     - Update frequency & per-token relative delta norm ||Delta S_t|| / ||S_t||.
     - Sparsity / small-element fraction in Delta S_t.
     - Temporal predictability (cosine autocorrelation of Delta S_t vs Delta S_{t-1}).
     - Spatial low-rank structure (singular value spectrum & effective rank + energy @ rank 25%/50%).
     - Spectral energy concentration (DCT & FFT low-frequency energy capture @ 25%/50%).
  3. Calibrates and saves PCA bases per layer/tensor for Method 2 (E2-PCA).
"""

from __future__ import annotations

import gc
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from src.common import (
    ModelConfig,
    count_parameters,
    cuda_sync,
    default_deltastream_pattern,
    get_device,
    measure_cuda_vram,
    model_weight_bytes,
    reset_cuda_peak,
    set_seed,
    tensor_nbytes,
)
from src.datasets import ensure_real_text_corpus
from src.deltastream import DeltaStreamLM
from src.state_compression import build_dct_matrix
from src.transformer import RoPETransformerLM

RESULTS_DIR = ROOT / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints"


def effective_rank(mat: torch.Tensor) -> Tuple[float, float, float]:
    """Compute Shannon effective rank and cumulative energy captured at 25% & 50% rank."""
    # mat: (..., m, n)
    sv = torch.linalg.svdvals(mat.float())  # (..., r)
    s2 = sv.pow(2)
    tot = s2.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    p = (s2 / tot).clamp(min=1e-12)
    ent = -(p * p.log()).sum(dim=-1)
    erank = float(ent.exp().mean().item())
    r = sv.shape[-1]
    k25 = max(1, int(round(0.25 * r)))
    k50 = max(1, int(round(0.50 * r)))
    e25 = float((s2[..., :k25].sum(dim=-1) / tot.squeeze(-1)).mean().item())
    e50 = float((s2[..., :k50].sum(dim=-1) / tot.squeeze(-1)).mean().item())
    return erank, e25, e50


def spectral_energy_capture(mat: torch.Tensor) -> Dict[str, float]:
    """Measure DCT and rFFT energy concentration along last axis."""
    x = mat.float()
    n = x.shape[-1]
    B_dct = build_dct_matrix(n, x.device)
    C_dct = torch.matmul(x, B_dct.transpose(0, 1))
    e_dct = C_dct.pow(2)
    tot = e_dct.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    k25 = max(1, int(round(0.25 * n)))
    k50 = max(1, int(round(0.50 * n)))
    dct_e25 = float((e_dct[..., :k25].sum(dim=-1) / tot.squeeze(-1)).mean().item())
    dct_e50 = float((e_dct[..., :k50].sum(dim=-1) / tot.squeeze(-1)).mean().item())

    spec = torch.fft.rfft(x, dim=-1, norm="ortho")
    e_fft = spec.abs().pow(2)
    tot_f = e_fft.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    nf = spec.shape[-1]
    kf25 = max(1, int(round(0.25 * nf)))
    kf50 = max(1, int(round(0.50 * nf)))
    fft_e25 = float((e_fft[..., :kf25].sum(dim=-1) / tot_f.squeeze(-1)).mean().item())
    fft_e50 = float((e_fft[..., :kf50].sum(dim=-1) / tot_f.squeeze(-1)).mean().item())
    return {
        "dct_energy_25pct": dct_e25,
        "dct_energy_50pct": dct_e50,
        "fft_energy_25pct": fft_e25,
        "fft_energy_50pct": fft_e50,
    }


def profile_scale_vram_breakdown(device: torch.device) -> List[Dict]:
    """Measure M_weights, M_state (by tier), M_activation+workspace, and TF KV-cache across scales."""
    scale_specs = [
        ("2.5M (Trained 4L)", ModelConfig(vocab_size=256, d_model=256, n_layers=4, n_heads=4, d_k=32, d_v=64, d_ff=704, layer_types=["DF", "SC", "DF", "AV"], n_slots=64)),
        ("16M (Paper 8L)", ModelConfig(vocab_size=65536, d_emb=256, d_model=384, n_layers=8, n_heads=6, d_k=32, d_v=64, n_slots=64)),
        ("64M (Paper 12L)", ModelConfig(vocab_size=65536, d_emb=256, d_model=576, n_layers=12, n_heads=9, d_k=32, d_v=64, n_slots=64)),
        ("128M (Paper 16L)", ModelConfig(vocab_size=65536, d_emb=256, d_model=768, n_layers=16, n_heads=12, d_k=32, d_v=64, d_ff=2848, n_slots=64)),
    ]

    rows = []
    for label, cfg in scale_specs:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            reset_cuda_peak()

        ds = DeltaStreamLM(cfg).to(device=device, dtype=torch.bfloat16).eval()
        w_bytes = model_weight_bytes(ds)
        n_params = count_parameters(ds)

        st = ds.init_state(1, device=device, dtype=torch.bfloat16)
        tier_total = st.nbytes_by_tier()
        tier_primary = st.primary_state_nbytes_by_tier()

        # Measure real single-token decode peak VRAM (M_total = M_weights + M_state + M_act + M_ws)
        tok = torch.randint(0, cfg.vocab_size, (1, 1), device=device)
        with torch.no_grad():
            # warmup
            _, st = ds(tok, state=st, return_state=True)
            cuda_sync()
            reset_cuda_peak()
            vram_before = measure_cuda_vram()["allocated"]
            _, st = ds(tok, state=st, return_state=True)
            cuda_sync()
            vram_after = measure_cuda_vram()

        peak_alloc = vram_after["peak_allocated"]
        act_ws = max(0, peak_alloc - w_bytes - tier_total["total"])

        # Analytical matched Transformer MHA & GQA-4 KV cache at T=32k & T=128k (BF16)
        head_dim = cfg.d_model // cfg.n_heads
        tf_kv_32k = 2 * cfg.n_layers * cfg.n_heads * head_dim * 32768 * 2
        tf_kv_128k = 2 * cfg.n_layers * cfg.n_heads * head_dim * 131072 * 2
        tf_gqa4_128k = tf_kv_128k // min(4, cfg.n_heads)

        state_pct_of_weights = 100.0 * tier_total["total"] / max(1, w_bytes)
        state_pct_of_peak = 100.0 * tier_total["total"] / max(1, peak_alloc)

        row = {
            "scale": label,
            "n_params": n_params,
            "layer_types": "".join(cfg.layer_types),
            "M_weights_bytes": w_bytes,
            "M_state_total_bytes": tier_total["total"],
            "M_state_primary_bytes": tier_primary["total"],
            "M_state_DF_bytes": tier_total["DF"],
            "M_state_SC_bytes": tier_total["SC"],
            "M_state_AV_bytes": tier_total["AV"],
            "M_act_workspace_bytes": act_ws,
            "M_peak_vram_bytes": peak_alloc,
            "state_share_of_weights_pct": state_pct_of_weights,
            "state_share_of_peak_pct": state_pct_of_peak,
            "TF_MHA_KV_32k_bytes": tf_kv_32k,
            "TF_MHA_KV_128k_bytes": tf_kv_128k,
            "TF_GQA4_KV_128k_bytes": tf_gqa4_128k,
            "DS_vs_TF_MHA_128k_ratio": tf_kv_128k / max(1, tier_total["total"]),
        }
        rows.append(row)
        print(
            f"  [{label:18s}] Params={n_params/1e6:6.2f}M | Weights={w_bytes/1e6:6.2f}MB | "
            f"State={tier_total['total']/1024:7.1f}KB (DF={tier_total['DF']/1024:.1f}KB, "
            f"SC={tier_total['SC']/1024:.1f}KB, AV={tier_total['AV']/1024:.1f}KB) | "
            f"State/Peak={state_pct_of_peak:.3f}% | TF_KV@128k={tf_kv_128k/1e9:.2f}GB "
            f"({row['DS_vs_TF_MHA_128k_ratio']:.0f}x)"
        )
        del ds, st
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return rows


def profile_trained_state_dynamics(device: torch.device) -> Tuple[Dict, Dict]:
    """Run trained DS_LM_3tier step-by-step on held-out real text to inspect:
    - per-layer state shapes, norms, delta distributions, sparsity
    - temporal autocorrelation of Delta S_t (justifying E1/E3)
    - singular value spectra & effective rank (justifying E4)
    - DCT/FFT spectral concentration (justifying E2)
    - calibrate PCA bases for E2-PCA!
    """
    ckpt_path = CKPT_DIR / "DS_LM_3tier.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ModelConfig(**ckpt["config"])
    model = DeltaStreamLM(cfg).to(device=device, dtype=torch.bfloat16).eval()
    model.load_state_dict(ckpt["state_dict"])

    _, val_data, source_name = ensure_real_text_corpus()
    seq_len = 512
    x = val_data[:seq_len].unsqueeze(0).to(device)  # (1, 512)

    # Collect trajectories across 512 steps (after 32-step warmup)
    st = model.init_state(1, device=device, dtype=torch.bfloat16)
    prev_tensors: Dict[Tuple[int, str], torch.Tensor] = {}
    prev_deltas: Dict[Tuple[int, str], torch.Tensor] = {}

    rel_delta_norms: Dict[Tuple[int, str], List[float]] = {}
    delta_sparsity_10pct: Dict[Tuple[int, str], List[float]] = {}
    delta_autocorr: Dict[Tuple[int, str], List[float]] = {}
    state_samples_for_pca: Dict[Tuple[int, str], List[torch.Tensor]] = {}
    layer_meta: Dict[Tuple[int, str], Dict] = {}

    with torch.no_grad():
        for t in range(seq_len):
            _, st = model(x[:, t : t + 1], state=st, return_state=True)
            for idx, (ltype, lst) in enumerate(zip(st.layer_types, st.layers)):
                if ltype == "DF":
                    items = [("S", lst.S)]
                elif ltype == "SC":
                    items = [("W", lst.W)]
                else:
                    items = [("K_s", lst.K_s), ("V_s", lst.V_s)]

                for name, tensor in items:
                    tk = (idx, name)
                    tf32 = tensor.float()
                    if tk not in layer_meta:
                        layer_meta[tk] = {
                            "layer_idx": idx,
                            "layer_type": ltype,
                            "tensor_name": name,
                            "shape": list(tensor.shape),
                            "dtype": str(tensor.dtype),
                            "bytes": tensor_nbytes(tensor),
                        }
                        rel_delta_norms[tk] = []
                        delta_sparsity_10pct[tk] = []
                        delta_autocorr[tk] = []
                        state_samples_for_pca[tk] = []

                    if t >= 32 and tk in prev_tensors:
                        delta = tf32 - prev_tensors[tk]
                        s_norm = float(tf32.norm().item())
                        d_norm = float(delta.norm().item())
                        if s_norm > 1e-8:
                            rel_delta_norms[tk].append(d_norm / s_norm)
                        # Fraction of delta elements < 10% of delta RMS
                        d_rms = float(delta.pow(2).mean().sqrt().item())
                        if d_rms > 1e-8:
                            frac_small = float((delta.abs() < 0.1 * d_rms).float().mean().item())
                            delta_sparsity_10pct[tk].append(frac_small)
                        if tk in prev_deltas and d_norm > 1e-8:
                            pd_norm = float(prev_deltas[tk].norm().item())
                            if pd_norm > 1e-8:
                                ac = float(
                                    F.cosine_similarity(
                                        delta.reshape(1, -1), prev_deltas[tk].reshape(1, -1)
                                    ).item()
                                )
                                delta_autocorr[tk].append(ac)
                        prev_deltas[tk] = delta

                    # Sample every 8 steps after warmup for PCA calibration
                    if t >= 64 and (t % 8 == 0):
                        # Reshape (..., n) rows
                        state_samples_for_pca[tk].append(tf32.reshape(-1, tf32.shape[-1]).cpu())

                    prev_tensors[tk] = tf32

    # Compute final spectral + SVD + PCA statistics
    dynamics_report: Dict[str, Dict] = {}
    pca_bases: Dict[Tuple[int, str], torch.Tensor] = {}

    for tk, meta in layer_meta.items():
        final_t = prev_tensors[tk]
        erank, svd_e25, svd_e50 = effective_rank(final_t)
        spec = spectral_energy_capture(final_t)

        # Calibrate PCA basis along last dimension
        samples = torch.cat(state_samples_for_pca[tk], dim=0)  # (N_rows, n)
        samples_c = samples - samples.mean(dim=0, keepdim=True)
        cov = (samples_c.T @ samples_c) / max(1, samples_c.shape[0] - 1)
        eigvals, eigvecs = torch.linalg.eigh(cov)
        # Sort descending
        order = torch.argsort(eigvals, descending=True)
        eigvals = eigvals[order].clamp(min=0.0)
        eigvecs = eigvecs[:, order]  # columns are eigenvectors -> B = eigvecs.T (n, n)
        pca_bases[tk] = eigvecs.T.contiguous()

        n_dim = eigvals.shape[0]
        k25 = max(1, int(round(0.25 * n_dim)))
        k50 = max(1, int(round(0.50 * n_dim)))
        pca_e25 = float((eigvals[:k25].sum() / eigvals.sum().clamp(min=1e-12)).item())
        pca_e50 = float((eigvals[:k50].sum() / eigvals.sum().clamp(min=1e-12)).item())

        rd = rel_delta_norms[tk]
        sp = delta_sparsity_10pct[tk]
        ac = delta_autocorr[tk]

        rec = {
            **meta,
            "update_rate_nonzero_frac": sum(1 for v in rd if v > 1e-6) / max(1, len(rd)),
            "mean_rel_delta_norm": sum(rd) / max(1, len(rd)),
            "median_rel_delta_norm": sorted(rd)[len(rd) // 2] if rd else 0.0,
            "delta_small_elem_frac_10pct_rms": sum(sp) / max(1, len(sp)),
            "mean_delta_autocorr": sum(ac) / max(1, len(ac)),
            "effective_rank": erank,
            "max_possible_rank": min(final_t.shape[-2], final_t.shape[-1]),
            "svd_energy_25pct_rank": svd_e25,
            "svd_energy_50pct_rank": svd_e50,
            "pca_energy_25pct_dim": pca_e25,
            "pca_energy_50pct_dim": pca_e50,
            **spec,
        }
        key_str = f"L{tk[0]}_{meta['layer_type']}_{tk[1]}"
        dynamics_report[key_str] = rec
        print(
            f"  [{key_str:14s}] shape={str(meta['shape']):18s} {meta['bytes']:6d}B | "
            f"upd_rate={rec['update_rate_nonzero_frac']:.2f} | rel_dS={rec['mean_rel_delta_norm']:.4f} | "
            f"effRank={erank:5.2f}/{rec['max_possible_rank']:2d} (SVD@50%={svd_e50*100:5.1f}%) | "
            f"PCA@50%={pca_e50*100:5.1f}% | DCT@50%={spec['dct_energy_50pct']*100:5.1f}% | "
            f"autocorr={rec['mean_delta_autocorr']:+.3f}"
        )

    return dynamics_report, pca_bases


def main() -> None:
    device = get_device()
    set_seed(42)
    print("=" * 80)
    print("PHASE 0: Original DeltaStream State Anatomy & VRAM Decomposition")
    print("=" * 80)

    print("\n[0.1] VRAM Decomposition across Model Scales (1-token Decode, BF16, B=1):")
    scale_rows = profile_scale_vram_breakdown(device)

    print("\n[0.2] State Tensor Dynamics, Rank Structure & Spectral Concentration (Trained DS_LM_3tier, T=512):")
    dynamics, pca_bases = profile_trained_state_dynamics(device)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = RESULTS_DIR / "phase0_anatomy.json"
    report_path.write_text(
        json.dumps({"scale_vram_breakdown": scale_rows, "state_dynamics": dynamics}, indent=2),
        encoding="utf-8",
    )
    pca_path = RESULTS_DIR / "phase0_pca_bases.pt"
    torch.save(pca_bases, pca_path)
    print(f"\nPhase 0 complete! Saved report -> {report_path}, PCA bases -> {pca_path}")


if __name__ == "__main__":
    main()
