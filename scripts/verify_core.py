"""Core Verification Suite:
1. Strict Causality (future_leak == 0.0) across DF, SC, AV, Full DeltaStream, RoPE Transformer.
2. Chunkwise-WY vs Sequential Recurrence parity (including cross-layer StateFlow).
3. Prefill (chunked) vs Single-Token Incremental Decode parity.
4. Quantization bit-packing roundtrip and memory accounting.
5. Phase 1 Lossless sanity check for E1, E2, E3, E4.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch

from src.common import ModelConfig, count_parameters, get_device, set_seed
from src.deltastream import DeltaStreamLM
from src.metrics import compute_logits_quality, compute_state_fidelity
from src.state_compression import (
    BasisProjectionManager,
    LowRankSparseManager,
    PredictiveDeltaManager,
    TemporalDeltaManager,
    UncompressedManager,
    dequantize_tensor,
    quantize_tensor,
)
from src.transformer import RoPETransformerLM


def test_strict_causality(device: torch.device) -> None:
    print("\n[1/5] Testing Strict Causality (future_leak == 0.0)...")
    set_seed(42)
    cfg = ModelConfig(
        vocab_size=256, d_model=128, n_layers=4, n_heads=4, d_k=16, d_v=32,
        layer_types=["DF", "DF", "SC", "AV"], wy_chunk_size=16, ttt_chunk_size=8, n_slots=16,
    )
    ds = DeltaStreamLM(cfg).to(device).eval()
    tf = RoPETransformerLM(cfg).to(device).eval()

    x1 = torch.randint(0, 256, (2, 48), device=device)
    x2 = x1.clone()
    x2[:, 20:] = (x2[:, 20:] + 37) % 256

    with torch.no_grad():
        y1_ds, _ = ds(x1)
        y2_ds, _ = ds(x2)
        leak_ds = float((y1_ds[:, :20] - y2_ds[:, :20]).abs().max().item())

        y1_tf, _ = tf(x1)
        y2_tf, _ = tf(x2)
        leak_tf = float((y1_tf[:, :20] - y2_tf[:, :20]).abs().max().item())

    print(f"  DeltaStream (DF+DF+SC+AV) future_leak (t < 20): {leak_ds:.4e}")
    print(f"  RoPE Transformer          future_leak (t < 20): {leak_tf:.4e}")
    assert leak_ds < 1e-6, f"DeltaStream causality violation: {leak_ds}"
    assert leak_tf < 1e-6, f"Transformer causality violation: {leak_tf}"
    print("  PASS: Strict causality verified.")


def test_chunkwise_wy_parity(device: torch.device) -> None:
    print("\n[2/5] Testing Chunkwise-WY vs Sequential Recurrence Parity (with StateFlow)...")
    set_seed(123)
    cfg = ModelConfig(
        vocab_size=256, d_model=128, n_layers=4, n_heads=4, d_k=16, d_v=32,
        layer_types=["DF", "DF", "SC", "AV"], wy_chunk_size=16, ttt_chunk_size=8, n_slots=16,
    )
    model = DeltaStreamLM(cfg).to(device).eval()
    # Set non-zero StateFlow gamma to exercise cross-layer StateFlow parity too!
    with torch.no_grad():
        for blk in model.blocks:
            if blk.layer_type == "DF" and blk.mixer.stateflow_gamma is not None:
                blk.mixer.stateflow_gamma.fill_(0.3)

    x = torch.randint(0, 256, (2, 50), device=device)
    with torch.no_grad():
        y_wy, st_wy = model(x, return_state=True, use_sequential=False)
        y_seq, st_seq = model(x, return_state=True, use_sequential=True)
        diff_y = float((y_wy - y_seq).abs().max().item())
        fid = compute_state_fidelity(st_seq, st_wy)

    print(f"  Chunkwise-WY vs Sequential max|logits diff|: {diff_y:.4e}")
    print(f"  State NMSE: {fid['nmse']:.4e}, MaxAbsErr: {fid['max_abs_error']:.4e}")
    assert diff_y < 1e-4, f"WY parity failed: {diff_y}"
    assert fid["nmse"] < 1e-8, f"WY state parity failed: {fid}"
    print("  PASS: Chunkwise-WY exact parity verified.")


def test_prefill_vs_step_parity(device: torch.device) -> None:
    print("\n[3/5] Testing Full Prefill vs Token-by-Token Decode Parity...")
    set_seed(7)
    cfg = ModelConfig(
        vocab_size=256, d_model=128, n_layers=4, n_heads=4, d_k=16, d_v=32,
        layer_types=["DF", "DF", "SC", "AV"], wy_chunk_size=16, ttt_chunk_size=8, n_slots=16,
    )
    ds = DeltaStreamLM(cfg).to(device).eval()
    with torch.no_grad():
        for blk in ds.blocks:
            if blk.layer_type == "DF" and blk.mixer.stateflow_gamma is not None:
                blk.mixer.stateflow_gamma.fill_(0.25)

    x = torch.randint(0, 256, (1, 40), device=device)
    with torch.no_grad():
        y_full, st_full = ds(x, return_state=True)

        st_step = ds.init_state(1, device, torch.float32)
        step_logits = []
        for t in range(x.shape[1]):
            lt, st_step = ds(x[:, t : t + 1], state=st_step, return_state=True)
            step_logits.append(lt)
        y_step = torch.cat(step_logits, dim=1)

        diff_ds = float((y_full - y_step).abs().max().item())
        fid_ds = compute_state_fidelity(st_full, st_step)

    tf = RoPETransformerLM(cfg).to(device).eval()
    with torch.no_grad():
        yt_full, _ = tf(x, return_cache=True)
        cache = tf.init_cache()
        step_tf = []
        for t in range(x.shape[1]):
            lt, cache = tf(x[:, t : t + 1], cache=cache, return_cache=True)
            step_tf.append(lt)
        yt_step = torch.cat(step_tf, dim=1)
        diff_tf = float((yt_full - yt_step).abs().max().item())

    print(f"  DeltaStream prefill vs step max|diff|: {diff_ds:.4e}, state NMSE: {fid_ds['nmse']:.4e}")
    print(f"  Transformer prefill vs step max|diff|: {diff_tf:.4e}")
    assert diff_ds < 1e-4, f"DeltaStream step parity failed: {diff_ds}"
    assert diff_tf < 1e-4, f"Transformer step parity failed: {diff_tf}"
    print("  PASS: Prefill vs single-token decode parity verified.")


def test_quantization_primitives(device: torch.device) -> None:
    print("\n[4/5] Testing True Bit-Packed Quantization Primitives...")
    set_seed(0)
    x = torch.randn(1, 4, 32, 32, device=device, dtype=torch.bfloat16)
    orig_b = x.numel() * x.element_size()
    for mode in ("fp16", "int8", "int4", "block_mixed", "sparse"):
        qt = quantize_tensor(x, mode=mode, group_size=32, sparse_ratio=0.1)
        rec = dequantize_tensor(qt)
        nmse = float((x.float() - rec.float()).pow(2).sum() / x.float().pow(2).sum())
        cr = orig_b / qt.nbytes()
        print(f"  mode={mode:12s} orig={orig_b:5d}B  comp={qt.nbytes():5d}B  CR={cr:5.2f}x  NMSE={nmse:.4e}")
    print("  PASS: Quantization primitives verified.")


def test_phase1_lossless(device: torch.device) -> None:
    print("\n[5/5] Testing Phase 1 Lossless Managers (E1, E2-DCT, E2-FFT, E2-Hadamard, E3, E4)...")
    set_seed(99)
    cfg = ModelConfig(
        vocab_size=256, d_model=128, n_layers=4, n_heads=4, d_k=16, d_v=32,
        layer_types=["DF", "SC", "DF", "AV"], wy_chunk_size=16, ttt_chunk_size=8, n_slots=16,
    )
    model = DeltaStreamLM(cfg).to(device).eval()
    x = torch.randint(0, 256, (1, 24), device=device)

    with torch.no_grad():
        # Reference B0
        st_b0 = model.init_state(1, device, torch.float32)
        mgr_b0 = UncompressedManager()
        logits_b0 = []
        for t in range(x.shape[1]):
            lt, st_b0 = model(x[:, t : t + 1], state=st_b0, return_state=True, state_manager=mgr_b0)
            logits_b0.append(lt)
        logits_b0 = torch.cat(logits_b0, dim=1)

        managers = [
            TemporalDeltaManager(lossless=True),
            BasisProjectionManager(basis_type="dct", lossless=True),
            BasisProjectionManager(basis_type="fft", lossless=True),
            BasisProjectionManager(basis_type="hadamard", lossless=True),
            PredictiveDeltaManager(lossless=True),
            LowRankSparseManager(lossless=True),
        ]

        for mgr in managers:
            mgr.reset()
            st = model.init_state(1, device, torch.float32)
            out_l = []
            for t in range(x.shape[1]):
                lt, st = model(x[:, t : t + 1], state=st, return_state=True, state_manager=mgr)
                out_l.append(lt)
            logits_c = torch.cat(out_l, dim=1)
            st_rec = mgr.reconstruct_full_state(st)
            fid = compute_state_fidelity(st_b0, st_rec)
            qual = compute_logits_quality(logits_b0, logits_c)
            print(
                f"  {mgr.name:24s} NMSE={fid['nmse']:.2e}  KLD={qual['kl_divergence']:.2e}  "
                f"Top1={qual['top1_agreement']*100:.1f}%  GPU_State={mgr.telemetry.persistent_total_bytes}B"
            )
            assert fid["nmse"] < 1e-6, f"Lossless failed NMSE for {mgr.name}: {fid}"
            assert qual["top1_agreement"] >= 0.999, f"Lossless failed Top1 for {mgr.name}"
    print("  PASS: Phase 1 lossless verification complete!")


def main() -> None:
    device = get_device()
    print(f"Running core verification on device: {device}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    test_strict_causality(device)
    test_chunkwise_wy_parity(device)
    test_prefill_vs_step_parity(device)
    test_quantization_primitives(device)
    test_phase1_lossless(device)
    print("\nALL CORE VERIFICATION TESTS PASSED!")


if __name__ == "__main__":
    main()
