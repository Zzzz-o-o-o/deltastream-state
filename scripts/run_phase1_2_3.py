"""Phases 1, 2, and 3 Controlled State-Compression Experiments (B0 vs E1-E8).

Fixed Controls:
  - Identical trained checkpoint: DS_LM_3tier (and matched T0_LM RoPE Transformer reference)
  - Identical BF16 weights, identical input byte sequence, identical initial state, identical GPU
  - Evaluates BOTH Greedy / Teacher-forced next-token distribution AND Sampling divergence!

Runs:
  - Phase 1: Lossless verification of E1, E2 (DCT/FFT/Hadamard/PCA), E3, E4 (confirming exact parity)
  - Phase 2: Lossy compression sweeps across E1, E2, E3, E4, E5 (FP16 / INT8 / INT4 / BlockMixed / Sparse)
  - Phase 3: Combination experiments E6 (E1+E2), E7 (E3+E4), E8 (E3+E4+E5) + Sampling check
Outputs:
  - results/phase1_2_3_results.csv (exact Section 6 CSV schema)
  - results/phase1_2_3_summary.json (detailed metrics including per-tier NMSE & Sampling eval)
"""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from src.common import (
    ModelConfig,
    cuda_sync,
    get_device,
    measure_cuda_vram,
    model_weight_bytes,
    reset_cuda_peak,
    set_seed,
)
from src.datasets import ensure_real_text_corpus
from src.deltastream import DeltaStreamLM
from src.metrics import (
    ExperimentRow,
    compute_logits_quality,
    compute_state_fidelity,
    write_results_csv,
)
from src.state_compression import (
    BaseStateManager,
    BasisProjectionManager,
    FullCombinedManager,
    HierarchicalArchiveManager,
    LowRankSparseManager,
    PredictiveDeltaManager,
    PredictiveLowRankManager,
    TemporalBasisManager,
    TemporalDeltaManager,
    UncompressedManager,
)
from src.transformer import RoPETransformerLM

RESULTS_DIR = ROOT / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints"


def run_single_condition(
    phase: str,
    method_id: str,
    precision_label: str,
    model: DeltaStreamLM,
    manager: BaseStateManager,
    input_ids: torch.Tensor,
    target_ids: torch.Tensor,
    prefill_len: int,
    base_logits_decode: Optional[torch.Tensor],
    base_final_state: Optional[object],
    base_state_bytes: int,
    base_peak_vram: int,
    device: torch.device,
    notes: str = "",
) -> Tuple[ExperimentRow, torch.Tensor, object, Dict[str, float]]:
    """Run controlled prefill + token-by-token decode with a given StateManager."""
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        reset_cuda_peak()

    manager.reset()
    B, T_total = input_ids.shape
    decode_len = T_total - prefill_len
    w_dtype = model.tok_emb.weight.dtype

    with torch.no_grad():
        st = model.init_state(B, device=device, dtype=w_dtype)

        # Prefill phase (uncompressed prefill into initial context state, then step-by-step compression during decode,
        # OR step-by-step through full sequence so compression applies over the entire decode trajectory)
        cuda_sync()
        t_pre0 = time.perf_counter()
        if prefill_len > 0:
            _, st = model(input_ids[:, :prefill_len], state=st, return_state=True)
            # Compress initial state after prefill if using a compression manager
            if not isinstance(manager, UncompressedManager):
                init_empty = model.init_state(B, device=device, dtype=w_dtype)
                new_layers = []
                for idx, (lt, ls_prev, ls_cur) in enumerate(zip(st.layer_types, init_empty.layers, st.layers)):
                    new_layers.append(manager.compress_layer_state(idx, lt, ls_prev, ls_cur, step_idx=prefill_len))
                st.layers = new_layers
        cuda_sync()
        t_pre = time.perf_counter() - t_pre0
        prefill_tps = prefill_len / max(t_pre, 1e-9)

        manager.telemetry.reset_timers()
        reset_cuda_peak()

        # Token-by-token decode phase
        decode_logits_list = []
        cuda_sync()
        t_dec0 = time.perf_counter()
        for t in range(prefill_len, T_total):
            lt, st = model(
                input_ids[:, t : t + 1],
                state=st,
                return_state=True,
                state_manager=manager,
            )
            decode_logits_list.append(lt)
        cuda_sync()
        t_dec = time.perf_counter() - t_dec0

        peak_vram = measure_cuda_vram()["peak_allocated"]
        decode_logits = torch.cat(decode_logits_list, dim=1)  # (B, decode_len, V)
        final_state_rec = manager.reconstruct_full_state(st)

    decode_tps = decode_len / max(t_dec, 1e-9)
    update_lat_ms = (t_dec / max(1, decode_len)) * 1000.0
    comp_lat_ms = (manager.telemetry.compression_time_s / max(1, decode_len)) * 1000.0
    rec_lat_ms = (manager.telemetry.reconstruction_time_s / max(1, decode_len)) * 1000.0

    state_bytes = manager.telemetry.persistent_total_bytes
    pers_vram = manager.telemetry.persistent_primary_bytes
    temp_vram = manager.telemetry.peak_temp_vram_bytes
    sys_ram = manager.telemetry.system_ram_bytes
    pcie_bytes = manager.telemetry.pcie_h2d_bytes + manager.telemetry.pcie_d2h_bytes

    ref_state_b = base_state_bytes if base_state_bytes > 0 else state_bytes
    ref_peak_b = base_peak_vram if base_peak_vram > 0 else peak_vram
    cr = ref_state_b / max(1, state_bytes)
    vram_red = 1.0 - (peak_vram / max(1, ref_peak_b))

    if base_final_state is not None:
        fid = compute_state_fidelity(base_final_state, final_state_rec)
    else:
        fid = {"nmse": 0.0, "cosine_similarity": 1.0, "max_abs_error": 0.0, "relative_l2_error": 0.0}

    ref_logits = base_logits_decode if base_logits_decode is not None else decode_logits
    dec_targets = target_ids[:, prefill_len:T_total]
    qual = compute_logits_quality(ref_logits, decode_logits, targets=dec_targets, temperature=1.0, top_k=5)

    row = ExperimentRow(
        phase=phase,
        method=method_id,
        precision=precision_label,
        context_length=T_total,
        state_bytes=state_bytes,
        persistent_vram=pers_vram,
        temp_vram=temp_vram,
        peak_vram=peak_vram,
        system_ram=sys_ram,
        pcie_transfer=pcie_bytes,
        compression_ratio=cr,
        vram_reduction=vram_red,
        prefill_tps=prefill_tps,
        decode_tps=decode_tps,
        update_latency_ms=update_lat_ms,
        compression_latency_ms=comp_lat_ms,
        reconstruction_latency_ms=rec_lat_ms,
        nmse=fid["nmse"],
        cosine_similarity=fid["cosine_similarity"],
        max_abs_error=fid["max_abs_error"],
        relative_l2_error=fid["relative_l2_error"],
        kl_divergence=qual["kl_divergence"],
        top1_agreement=qual["top1_agreement"],
        top5_agreement=qual["top5_agreement"],
        perplexity=qual["perplexity_comp"],
        bpc=qual["bpc_comp"],
        task_accuracy=qual["task_accuracy"],
        notes=notes,
    )
    extra_detail = {**fid, **qual, "predictor_overhead_bytes": manager.telemetry.predictor_overhead_bytes}
    return row, decode_logits, final_state_rec, extra_detail


def evaluate_sampling_stability(
    model: DeltaStreamLM,
    prompt_ids: torch.Tensor,
    managers: List[Tuple[str, BaseStateManager]],
    gen_tokens: int,
    device: torch.device,
    temperature: float = 0.8,
) -> Dict[str, Dict[str, float]]:
    """Evaluate free-running Greedy & Sampling (T=0.8) trajectory agreement vs B0."""
    w_dtype = model.tok_emb.weight.dtype
    results: Dict[str, Dict[str, float]] = {}

    def _run_gen(mgr: BaseStateManager, greedy: bool) -> Tuple[List[int], torch.Tensor]:
        set_seed(2026)
        mgr.reset()
        with torch.no_grad():
            st = model.init_state(1, device=device, dtype=w_dtype)
            logits, st = model(prompt_ids, state=st, return_state=True)
            if not isinstance(mgr, UncompressedManager):
                init_e = model.init_state(1, device=device, dtype=w_dtype)
                st.layers = [
                    mgr.compress_layer_state(i, lt, p, c, step_idx=prompt_ids.shape[1])
                    for i, (lt, p, c) in enumerate(zip(st.layer_types, init_e.layers, st.layers))
                ]
            cur_logits = logits[:, -1:, :]
            toks = []
            all_logits = []
            for step in range(gen_tokens):
                all_logits.append(cur_logits)
                if greedy:
                    nxt = cur_logits.argmax(dim=-1)
                else:
                    probs = F.softmax(cur_logits.float() / temperature, dim=-1)
                    nxt = torch.multinomial(probs.squeeze(1), num_samples=1)
                toks.append(int(nxt.item()))
                cur_logits, st = model(nxt, state=st, return_state=True, state_manager=mgr)
        return toks, torch.cat(all_logits, dim=1)

    b0_mgr = UncompressedManager()
    b0_greedy_toks, b0_greedy_l = _run_gen(b0_mgr, greedy=True)
    b0_samp_toks, b0_samp_l = _run_gen(b0_mgr, greedy=False)

    for label, mgr in managers:
        g_toks, g_l = _run_gen(mgr, greedy=True)
        s_toks, s_l = _run_gen(mgr, greedy=False)

        # Prefix exact match length & token match rate
        g_prefix = 0
        for a, b in zip(b0_greedy_toks, g_toks):
            if a == b:
                g_prefix += 1
            else:
                break
        g_rate = sum(int(a == b) for a, b in zip(b0_greedy_toks, g_toks)) / gen_tokens
        s_rate = sum(int(a == b) for a, b in zip(b0_samp_toks, s_toks)) / gen_tokens
        q_samp = compute_logits_quality(b0_samp_l, s_l, temperature=temperature)
        results[label] = {
            "greedy_exact_prefix_len": g_prefix,
            "greedy_token_match_rate": g_rate,
            "sampling_token_match_rate": s_rate,
            "sampling_kld": q_samp["kl_divergence"],
        }
    return results


def main() -> None:
    device = get_device()
    set_seed(42)
    print("=" * 88)
    print("PHASES 1, 2, 3: Delta-State Compression Controlled Experiment (B0 vs E1-E8)")
    print("=" * 88)

    # Load trained DS_LM_3tier and matched T0_LM
    ds_ckpt = torch.load(CKPT_DIR / "DS_LM_3tier.pt", map_location=device, weights_only=False)
    ds_cfg = ModelConfig(**ds_ckpt["config"])
    model = DeltaStreamLM(ds_cfg).to(device=device, dtype=torch.bfloat16).eval()
    model.load_state_dict(ds_ckpt["state_dict"])

    tf_ckpt = torch.load(CKPT_DIR / "T0_LM.pt", map_location=device, weights_only=False)
    tf_cfg = ModelConfig(**tf_ckpt["config"])
    tf_model = RoPETransformerLM(tf_cfg).to(device=device, dtype=torch.bfloat16).eval()
    tf_model.load_state_dict(tf_ckpt["state_dict"])

    pca_bases = torch.load(RESULTS_DIR / "phase0_pca_bases.pt", map_location="cpu", weights_only=False)

    # Fixed evaluation sequence from held-out real English text
    _, val_data, source_name = ensure_real_text_corpus()
    prefill_len = 128
    decode_len = 128
    total_len = prefill_len + decode_len
    input_ids = val_data[:total_len].unsqueeze(0).to(device)
    target_ids = val_data[1 : total_len + 1].unsqueeze(0).to(device)

    # Evaluate matched RoPE Transformer T0 on identical sequence for reference
    with torch.no_grad():
        reset_cuda_peak()
        cache = tf_model.init_cache()
        cuda_sync()
        t0 = time.perf_counter()
        _, cache = tf_model(input_ids[:, :prefill_len], cache=cache, return_cache=True)
        cuda_sync()
        tf_pre_s = time.perf_counter() - t0

        tf_logits_list = []
        cuda_sync()
        t1 = time.perf_counter()
        for t in range(prefill_len, total_len):
            lt, cache = tf_model(input_ids[:, t : t + 1], cache=cache, return_cache=True)
            tf_logits_list.append(lt)
        cuda_sync()
        tf_dec_s = time.perf_counter() - t1
        tf_peak = measure_cuda_vram()["peak_allocated"]
        tf_logits = torch.cat(tf_logits_list, dim=1)
        tf_ce = float(
            F.cross_entropy(
                tf_logits.float().reshape(-1, tf_logits.shape[-1]),
                target_ids[:, prefill_len:total_len].reshape(-1),
            ).item()
        )
        tf_ref = {
            "kv_cache_bytes": cache.nbytes(),
            "peak_vram": tf_peak,
            "prefill_tps": prefill_len / max(tf_pre_s, 1e-9),
            "decode_tps": decode_len / max(tf_dec_s, 1e-9),
            "bpc": tf_ce / math.log(2.0),
            "perplexity": math.exp(tf_ce),
            "next_byte_acc": float(
                (tf_logits.argmax(dim=-1) == target_ids[:, prefill_len:total_len]).float().mean().item()
            ),
        }
    print(
        f"\n[Reference T0: Matched RoPE Transformer] KV={tf_ref['kv_cache_bytes']/1024:.1f}KB | "
        f"BPC={tf_ref['bpc']:.4f} | PPL={tf_ref['perplexity']:.2f} | "
        f"Acc={tf_ref['next_byte_acc']*100:.2f}% | Dec={tf_ref['decode_tps']:.0f} tok/s"
    )

    rows: List[ExperimentRow] = []
    details: Dict[str, Dict] = {"T0_Transformer_Ref": tf_ref}

    # ------------------------------------------------------------------
    # Baseline B0: Uncompressed DeltaStream
    # ------------------------------------------------------------------
    b0_row, b0_logits, b0_state, b0_det = run_single_condition(
        phase="Baseline",
        method_id="B0",
        precision_label="BF16",
        model=model,
        manager=UncompressedManager(),
        input_ids=input_ids,
        target_ids=target_ids,
        prefill_len=prefill_len,
        base_logits_decode=None,
        base_final_state=None,
        base_state_bytes=0,
        base_peak_vram=0,
        device=device,
        notes="Original uncompressed DeltaStream (DF+SC+DF+AV)",
    )
    rows.append(b0_row)
    details["B0"] = b0_det
    base_state_b = b0_row.state_bytes
    base_peak_b = b0_row.peak_vram
    print(
        f"[B0  Original DeltaStream] State={base_state_b/1024:.1f}KB | PeakVRAM={base_peak_b/1e6:.2f}MB | "
        f"BPC={b0_row.bpc:.4f} | PPL={b0_row.perplexity:.2f} | Acc={b0_row.task_accuracy*100:.2f}% | "
        f"Dec={b0_row.decode_tps:.0f} tok/s"
    )

    # ------------------------------------------------------------------
    # Phase 1: Lossless Verification (E1, E2, E3, E4)
    # ------------------------------------------------------------------
    print("\n--- Phase 1: Lossless Verification ---")
    phase1_specs = [
        ("E1-Lossless", "FP32-Hist", TemporalDeltaManager(lossless=True), "S0 + exact delta history"),
        ("E2-DCT-Lossless", "FP32", BasisProjectionManager(basis_type="dct", lossless=True), "Full orthonormal DCT"),
        ("E2-FFT-Lossless", "FP32", BasisProjectionManager(basis_type="fft", lossless=True), "Full rFFT/irFFT"),
        ("E2-Hadamard-Lossless", "FP32", BasisProjectionManager(basis_type="hadamard", lossless=True), "Full Walsh-Hadamard"),
        ("E2-PCA-Lossless", "FP32", BasisProjectionManager(basis_type="pca", lossless=True, pca_bases=pca_bases), "Full calibrated PCA"),
        ("E3-Lossless", "FP32", PredictiveDeltaManager(lossless=True), "Exact EMA predictor + residual"),
        ("E4-Lossless", "FP32", LowRankSparseManager(lossless=True), "Full SVD + exact residual"),
    ]
    for mid, plab, mgr, note in phase1_specs:
        r, _, _, det = run_single_condition(
            "Phase1_Lossless", mid, plab, model, mgr, input_ids, target_ids, prefill_len,
            b0_logits, b0_state, base_state_b, base_peak_b, device, notes=note,
        )
        rows.append(r)
        details[mid] = det
        print(
            f"  {mid:22s} | State={r.state_bytes/1024:7.1f}KB (CR={r.compression_ratio:4.2f}x) | "
            f"NMSE={r.nmse:.2e} | KLD={r.kl_divergence:.2e} | Top1={r.top1_agreement*100:5.1f}% | "
            f"Dec={r.decode_tps:5.0f} tok/s"
        )

    # ------------------------------------------------------------------
    # Phase 2: Lossy Compression (E1 - E5)
    # ------------------------------------------------------------------
    print("\n--- Phase 2: Lossy Compression Sweeps (E1 - E5) ---")
    phase2_specs = [
        # E1: Temporal Delta
        ("E1-FP16", "FP16", TemporalDeltaManager(precision="fp16"), "Delta FP16"),
        ("E1-INT8", "INT8", TemporalDeltaManager(precision="int8"), "Delta INT8 + INT8 resident"),
        ("E1-INT4", "INT4", TemporalDeltaManager(precision="int4"), "Delta INT4 packed"),
        ("E1-BlockMixed", "INT4/8", TemporalDeltaManager(precision="block_mixed"), "Adaptive block mixed INT4/INT8"),
        ("E1-Sparse25", "Sparse+INT8", TemporalDeltaManager(precision="sparse", sparse_ratio=0.25), "Top-25% sparse delta"),
        ("E1-Offload-INT8", "RAM+INT8", TemporalDeltaManager(precision="int8", offload_base=True, sync_interval=32), "Anchor in CPU RAM + INT8 GPU delta"),
        # E2: Basis Projection / Spectral
        ("E2-DCT-r75-INT8", "DCT75+INT8", BasisProjectionManager(basis_type="dct", keep_ratio=0.75, precision="int8"), "DCT 75% coeff INT8"),
        ("E2-DCT-r50-INT8", "DCT50+INT8", BasisProjectionManager(basis_type="dct", keep_ratio=0.50, precision="int8"), "DCT 50% coeff INT8"),
        ("E2-DCT-r50-INT4", "DCT50+INT4", BasisProjectionManager(basis_type="dct", keep_ratio=0.50, precision="int4"), "DCT 50% coeff INT4"),
        ("E2-FFT-r50-INT8", "FFT50+INT8", BasisProjectionManager(basis_type="fft", keep_ratio=0.50, precision="int8"), "rFFT 50% freq INT8"),
        ("E2-Hadamard-r50-INT8", "WHT50+INT8", BasisProjectionManager(basis_type="hadamard", keep_ratio=0.50, precision="int8"), "Hadamard top-50% energy INT8"),
        ("E2-PCA-r50-INT8", "PCA50+INT8", BasisProjectionManager(basis_type="pca", keep_ratio=0.50, precision="int8", pca_bases=pca_bases), "Phase0 PCA 50% INT8"),
        ("E2-PCA-r25-INT8", "PCA25+INT8", BasisProjectionManager(basis_type="pca", keep_ratio=0.25, precision="int8", pca_bases=pca_bases), "Phase0 PCA 25% INT8"),
        ("E2-RandProj-r50-INT8", "JL50+INT8", BasisProjectionManager(basis_type="random", keep_ratio=0.50, precision="int8"), "Random ortho proj 50% INT8"),
        # E3: Predictive Delta Coding
        ("E3-1st-INT8-EF", "INT8+EF", PredictiveDeltaManager(predictor="first_order", precision="int8", use_error_feedback=True), "1st-order pred + Error Feedback"),
        ("E3-EMA-INT8-EF", "INT8+EF", PredictiveDeltaManager(predictor="ema", precision="int8", use_error_feedback=True), "EMA pred + Error Feedback"),
        ("E3-EMA-INT4-EF", "INT4+EF", PredictiveDeltaManager(predictor="ema", precision="int4", use_error_feedback=True), "EMA pred INT4 + Error Feedback"),
        ("E3-EMA-INT4-noEF", "INT4", PredictiveDeltaManager(predictor="ema", precision="int4", use_error_feedback=False), "Ablation: EMA pred INT4 without EF"),
        ("E3-2nd-INT8-EF", "INT8+EF", PredictiveDeltaManager(predictor="second_order", precision="int8", use_error_feedback=True), "2nd-order pred + Error Feedback"),
        # E4: Low-Rank Delta + Sparse Residual
        ("E4-LR50-INT8", "LR50+INT8", LowRankSparseManager(rank_ratio=0.50, sparse_ratio=0.0, factor_precision="int8"), "Truncated SVD rank 50% INT8"),
        ("E4-LR25-INT8", "LR25+INT8", LowRankSparseManager(rank_ratio=0.25, sparse_ratio=0.0, factor_precision="int8"), "Truncated SVD rank 25% INT8"),
        ("E4-LR25-Sp5-INT8", "LR25+Sp5", LowRankSparseManager(rank_ratio=0.25, sparse_ratio=0.05, factor_precision="int8"), "SVD 25% + 5% Sparse Residual"),
        ("E4-LR25-Sp10-INT8", "LR25+Sp10", LowRankSparseManager(rank_ratio=0.25, sparse_ratio=0.10, factor_precision="int8"), "SVD 25% + 10% Sparse Residual"),
        ("E4-rSVD25-Sp5-INT8", "rSVD25+Sp5", LowRankSparseManager(rank_ratio=0.25, sparse_ratio=0.05, factor_precision="int8", svd_method="rsvd"), "Randomized SVD 25% + 5% Sparse"),
        ("E4-TierAware-DF_AV", "SVD(DF/AV)", LowRankSparseManager(rank_ratio=0.25, sparse_ratio=0.0, factor_precision="int8", target_tiers=("DF", "AV")), "Phase0-guided: SVD 25% on low-rank DF+AV only, keep full-rank SC intact"),
        # E5: Hierarchical State + Residual Archive
        ("E5-Compress-INT4+RAM", "INT4+RAM", HierarchicalArchiveManager(mode="compress", tier1_precision="int4", enable_df_residual_archive=True), "Tier1 INT4 GPU + Tier3 RAM exact residual"),
        ("E5-Retain-INT8+RAM", "INT8+Arch", HierarchicalArchiveManager(mode="retain", tier1_precision="int8", enable_df_residual_archive=False, strict_o1_gpu=True), "Tier1 INT8 GPU + Tier3 AV Slot Archive (strict O(1) GPU)"),
    ]

    for mid, plab, mgr, note in phase2_specs:
        r, _, _, det = run_single_condition(
            "Phase2_Lossy", mid, plab, model, mgr, input_ids, target_ids, prefill_len,
            b0_logits, b0_state, base_state_b, base_peak_b, device, notes=note,
        )
        rows.append(r)
        details[mid] = det
        print(
            f"  {mid:22s} | State={r.state_bytes/1024:6.1f}KB (CR={r.compression_ratio:4.2f}x) | "
            f"RAM={r.system_ram/1024:5.1f}KB | NMSE={r.nmse:.3e} | Cos={r.cosine_similarity:.4f} | "
            f"KLD={r.kl_divergence:.4f} | Top1={r.top1_agreement*100:5.1f}% | BPC={r.bpc:.4f} | "
            f"Dec={r.decode_tps:4.0f} tok/s"
        )

    # ------------------------------------------------------------------
    # Phase 3: Combination Experiments (E6, E7, E8)
    # ------------------------------------------------------------------
    print("\n--- Phase 3: Combination Experiments (E6, E7, E8) ---")
    phase3_specs = [
        ("E6-DCT50-INT8", "E1+E2", TemporalBasisManager(basis_type="dct", keep_ratio=0.50, precision="int8"), "Temporal Delta in DCT-50% INT8"),
        ("E6-WHT50-INT8", "E1+E2", TemporalBasisManager(basis_type="hadamard", keep_ratio=0.50, precision="int8"), "Temporal Delta in Hadamard-50% INT8"),
        ("E7-LR35-Sp5-INT8", "E3+E4", PredictiveLowRankManager(rank_ratio=0.35, sparse_ratio=0.05, precision="int8"), "Predictive + SVD 35% + 5% Sparse + EF"),
        ("E7-LR25-Sp5-INT8", "E3+E4", PredictiveLowRankManager(rank_ratio=0.25, sparse_ratio=0.05, precision="int8"), "Predictive + SVD 25% + 5% Sparse + EF"),
        ("E8-Compress-RAM", "E3+E4+E5", FullCombinedManager(mode="compress", rank_ratio=0.25, sparse_ratio=0.05, precision="int8", enable_df_residual_archive=True), "Predictive LR+Sparse + Tier3 RAM Residual"),
        ("E8-Retain-O1GPU", "E3+E4+E5", FullCombinedManager(mode="retain", rank_ratio=0.35, sparse_ratio=0.05, precision="int8", strict_o1_gpu=True), "Predictive LR+Sparse + Tier3 AV Archive (O(1) GPU)"),
    ]
    for mid, plab, mgr, note in phase3_specs:
        r, _, _, det = run_single_condition(
            "Phase3_Combined", mid, plab, model, mgr, input_ids, target_ids, prefill_len,
            b0_logits, b0_state, base_state_b, base_peak_b, device, notes=note,
        )
        rows.append(r)
        details[mid] = det
        print(
            f"  {mid:22s} | State={r.state_bytes/1024:6.1f}KB (CR={r.compression_ratio:4.2f}x) | "
            f"RAM={r.system_ram/1024:5.1f}KB | NMSE={r.nmse:.3e} | Cos={r.cosine_similarity:.4f} | "
            f"KLD={r.kl_divergence:.4f} | Top1={r.top1_agreement*100:5.1f}% | BPC={r.bpc:.4f} | "
            f"Dec={r.decode_tps:4.0f} tok/s"
        )

    # ------------------------------------------------------------------
    # Free-running Greedy & Sampling Divergence Evaluation (Section 4)
    # ------------------------------------------------------------------
    print("\n--- Free-Running Greedy & Sampling (T=0.8) Stability Check (64 generated bytes) ---")
    sampling_managers = [
        ("E1-INT8", TemporalDeltaManager(precision="int8")),
        ("E1-INT4", TemporalDeltaManager(precision="int4")),
        ("E1-BlockMixed", TemporalDeltaManager(precision="block_mixed")),
        ("E2-PCA-r50-INT8", BasisProjectionManager(basis_type="pca", keep_ratio=0.50, precision="int8", pca_bases=pca_bases)),
        ("E3-EMA-INT4-EF", PredictiveDeltaManager(predictor="ema", precision="int4", use_error_feedback=True)),
        ("E4-LR25-Sp5-INT8", LowRankSparseManager(rank_ratio=0.25, sparse_ratio=0.05, factor_precision="int8")),
        ("E5-Compress-INT4+RAM", HierarchicalArchiveManager(mode="compress", tier1_precision="int4", enable_df_residual_archive=True)),
        ("E7-LR35-Sp5-INT8", PredictiveLowRankManager(rank_ratio=0.35, sparse_ratio=0.05, precision="int8")),
        ("E8-Compress-RAM", FullCombinedManager(mode="compress", rank_ratio=0.25, sparse_ratio=0.05, precision="int8", enable_df_residual_archive=True)),
    ]
    sampling_res = evaluate_sampling_stability(
        model, input_ids[:, :64], sampling_managers, gen_tokens=64, device=device, temperature=0.8
    )
    for k, v in sampling_res.items():
        print(
            f"  {k:22s} | GreedyPrefix={v['greedy_exact_prefix_len']:2d}/64 | "
            f"GreedyMatch={v['greedy_token_match_rate']*100:5.1f}% | "
            f"SampMatch={v['sampling_token_match_rate']*100:5.1f}% | SampKLD={v['sampling_kld']:.4f}"
        )

    csv_path = RESULTS_DIR / "phase1_2_3_results.csv"
    write_results_csv(rows, csv_path)
    summary_path = RESULTS_DIR / "phase1_2_3_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "rows": [asdict(r) for r in rows],
                "details": details,
                "sampling_evaluation": sampling_res,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nPhases 1-3 complete! CSV -> {csv_path} | JSON -> {summary_path}")


if __name__ == "__main__":
    main()
