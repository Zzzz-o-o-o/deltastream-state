"""Test Decoupled High-Rank Lexical Archive Keys vs Shared Low-Rank Recurrent Keys in Archive Co-Training.

Hypothesis (derived from Phase 0 & Shared-Key Co-Training Position-Bucket Analysis):
  In Shared-Key Co-Training, sharing DeltaFlow's recurrent QAKS keys (`effRank ~ 3/32`) between
  local Householder recurrence S_t and long-range Tier-3 Archive retrieval creates a key-role
  tradeoff (+0.044 BPC penalty at pos 0..64 vs -0.040 BPC gain at pos 256..512).

  Decoupling the Archive Q/K head (dedicated causal 4-gram Conv1D INT8 keys in Tier-3 System RAM,
  with d_ff=672 so total parameter count 3.309M matches B0_DS_LM 3.307M!) frees S_t for pure
  local syntax while letting the archive learn high-rank orthogonal lexical keys (`effRank >> 3`).
"""

from __future__ import annotations

import copy
import gc
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from src.common import (
    ModelConfig,
    count_parameters,
    cuda_sync,
    get_device,
    measure_cuda_vram,
    reset_cuda_peak,
    set_seed,
)
from src.datasets import ensure_real_text_corpus
from src.deltastream import DeltaStreamLM
from src.state_compression import CoTrainedSystemRAMArchiveManager, quantize_tensor
from scripts.run_cotrain_lm_experiment import (
    evaluate_lm_heldout,
    evaluate_multilength_and_buckets,
    train_or_adapt_lm,
)

RESULTS_DIR = ROOT / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints"


def verify_decoupled_parity(device: torch.device) -> None:
    print("[Verify] Checking Decoupled-QK Causality & CPU-RAM Step-Decode Parity...", flush=True)
    set_seed(42)
    cfg = ModelConfig(
        vocab_size=256, d_model=128, n_layers=4, n_heads=4, d_k=16, d_v=32,
        layer_types=["DF", "SC", "DF", "AV"], wy_chunk_size=16, ttt_chunk_size=8, av_chunk_size=8,
        n_slots=16, use_co_archive=True, co_archive_decoupled_qk=True, co_archive_topk=6, co_archive_min_lag=4,
    )
    m = DeltaStreamLM(cfg).to(device).eval()
    x1 = torch.randint(0, 256, (2, 40), device=device)
    x2 = x1.clone()
    x2[:, 18:] = (x2[:, 18:] + 71) % 256
    with torch.no_grad():
        y1, _ = m(x1)
        y2, _ = m(x2)
        leak = float((y1[:, :18] - y2[:, :18]).abs().max().item())

    class FP32RAMMgr(CoTrainedSystemRAMArchiveManager):
        def _compress_primary(self, lidx, lt, pp, pn, s):
            pay = {k: ("direct", quantize_tensor(v, mode="fp32")) for k, v in pn.items()}
            return pay, sum(v[1].nbytes() for v in pay.values()), self._layer_archive_ram_bytes(lidx) if lt == "DF" else 0, 0

    mgr = FP32RAMMgr()
    x = torch.randint(0, 256, (1, 36), device=device)
    with torch.no_grad():
        y_qat, _ = m(x)
        st = m.init_state(1, device, torch.float32)
        yp, st = m(x[:, :10], state=st, return_state=True, state_manager=mgr)
        outs = [yp]
        for t in range(10, 36):
            yt, st = m(x[:, t : t + 1], state=st, return_state=True, state_manager=mgr)
            outs.append(yt)
        y_ram = torch.cat(outs, dim=1)
        diff = float((y_qat - y_ram).abs().max().item())
        t1 = float((y_qat.argmax(-1) == y_ram.argmax(-1)).float().mean().item())
    print(f"  future_leak={leak:.4e} | FP32 QAT vs CPU-RAM step max|diff|={diff:.4e} | Top1={t1*100:.1f}%", flush=True)
    assert leak < 1e-6 and diff < 1e-4 and t1 == 1.0


def main() -> None:
    device = get_device()
    verify_decoupled_parity(device)

    train_data, val_data, _ = ensure_real_text_corpus()

    # Parameter-matched Decoupled-QK config: d_ff=656 compensates for +133k dedicated archive Q/K params
    # -> 3.285M params (virtually identical to T0_LM 3.281M and slightly smaller than B0_DS_LM 3.307M!)
    dec_cfg = ModelConfig(
        vocab_size=256,
        d_model=256,
        n_layers=4,
        n_heads=4,
        d_k=32,
        d_v=64,
        d_ff=656,
        layer_types=["DF", "SC", "DF", "AV"],
        wy_chunk_size=32,
        ttt_chunk_size=16,
        av_chunk_size=16,
        n_slots=64,
        use_co_archive=True,
        co_archive_decoupled_qk=True,
        co_archive_topk=8,
        co_archive_min_lag=4,
    )

    m_t256_init = DeltaStreamLM(dec_cfg)
    print(f"\n[Decoupled-QK Parameter Budget] {count_parameters(m_t256_init)/1e6:.3f}M params (vs T0_LM 3.281M, B0_DS 3.307M)", flush=True)

    # 1. 1,200-step Scratch Training at T=256 (identical seed=42, B=24, lr=2e-3)
    m_t256, sum_t256 = train_or_adapt_lm(
        name="DS_LM_DecoupledCoTrain_T256",
        model=m_t256_init,
        cfg=dec_cfg,
        train_data=train_data,
        val_data=val_data,
        device=device,
        steps=1200,
        batch_size=24,
        seq_len=256,
        lr=2.0e-3,
        warmup=100,
        eval_every=200,
        seed=42,
    )

    # 2. Matched 400-step Long-Context Continuation at T=512 (identical seed=512, B=16, lr=5e-4)
    m_t512_init = copy.deepcopy(m_t256)
    m_t512, sum_t512 = train_or_adapt_lm(
        name="DS_LM_DecoupledCoTrain_T512",
        model=m_t512_init,
        cfg=dec_cfg,
        train_data=train_data,
        val_data=val_data,
        device=device,
        steps=400,
        batch_size=16,
        seq_len=512,
        lr=5e-4,
        warmup=40,
        eval_every=100,
        seed=512,
    )

    # 3. Multi-Length (T=256..2048) & Position-Bucket Evaluation
    eval_res = evaluate_multilength_and_buckets(
        {
            "DS_DecoupledCoTrain (T=256)": m_t256,
            "DS_DecoupledCoTrain (T=512)": m_t512,
        },
        val_data,
        device,
    )

    # 4. Inspect Effective Rank & Gate Statistics of Decoupled Archive Keys vs Shared Keys
    x_probe = val_data[:1024].unsqueeze(0).to(device)
    m_t512.eval()
    with torch.no_grad():
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _, _ = m_t512(x_probe)
    dec_gate_stats = {}
    for idx, blk in enumerate(m_t512.blocks):
        if blk.layer_type == "DF" and blk.mixer.last_gate_stats is not None:
            st = blk.mixer.last_gate_stats
            dec_gate_stats[f"L{idx}_DF"] = st
            print(
                f"  [Decoupled L{idx}_DF] mean_gate={st['mean_gate']:.3f} | max_gate={st['max_gate']:.3f} | "
                f"active(>0.2)={st['frac_active_gt_0p2']*100:5.1f}% | key_effRank={st.get('archive_key_eff_rank', 0):.2f}/32 | "
                f"mean_max_sim={st['mean_max_sim']:.3f}",
                flush=True,
            )

    # Also measure Shared-Key archive key effective rank for direct comparison!
    sh_ckpt = torch.load(CKPT_DIR / "DS_LM_ArchCoTrain_T512.pt", map_location=device, weights_only=False)
    sh_model = DeltaStreamLM(ModelConfig(**sh_ckpt["config"])).to(device).eval()
    sh_model.load_state_dict(sh_ckpt["best_state_dict"])
    with torch.no_grad():
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _, _ = sh_model(x_probe)
    sh_key_ranks = {}
    for idx, blk in enumerate(sh_model.blocks):
        if blk.layer_type == "DF" and blk.mixer.last_gate_stats is not None:
            er = blk.mixer.last_gate_stats.get("archive_key_eff_rank", 0.0)
            sh_key_ranks[f"L{idx}_DF"] = er
            print(f"  [Shared    L{idx}_DF] key_effRank={er:.2f}/32", flush=True)

    # 5. Suite C System-RAM Incremental Decode Check on DecoupledCoTrain (T=512 & T=1024)
    m_bf16 = copy.deepcopy(m_t512).to(device=device, dtype=torch.bfloat16).eval()
    ram_rows = []
    for T_total in (512, 1024):
        prefill_len = T_total - 128
        decode_len = 128
        x = val_data[:T_total].unsqueeze(0).to(device)
        y_dec = val_data[1 + prefill_len : T_total + 1].unsqueeze(0).to(device)
        with torch.no_grad():
            l_qat, _ = m_bf16(x)
            l_qat_dec = l_qat[:, prefill_len:T_total, :].float()
            log_p_qat = F.log_softmax(l_qat_dec.reshape(-1, 256), dim=-1)

        for mode_label, tier1_mode in [
            ("DecoupledCoTrain_RAM_BF16", "bf16"),
            ("DecoupledCoTrain_E5_RAM_INT8", "int8"),
        ]:
            gc.collect(); torch.cuda.empty_cache(); reset_cuda_peak()
            mgr = CoTrainedSystemRAMArchiveManager(tier1_mode=tier1_mode)
            mgr.reset()
            with torch.no_grad():
                st = m_bf16.init_state(1, device=device, dtype=torch.bfloat16)
                _, st = m_bf16(x[:, :prefill_len], state=st, return_state=True, state_manager=mgr)
                reset_cuda_peak()
                dec_l = []
                cuda_sync(); t1 = time.perf_counter()
                for t in range(prefill_len, T_total):
                    lt, st = m_bf16(x[:, t : t + 1], state=st, return_state=True, state_manager=mgr)
                    dec_l.append(lt)
                cuda_sync(); dt_c = time.perf_counter() - t1
                peak_c = measure_cuda_vram()["peak_allocated"]
                l_c = torch.cat(dec_l, dim=1).float()
                ce_c = float(F.cross_entropy(l_c.reshape(-1, 256), y_dec.reshape(-1)).item())
                log_p_c = F.log_softmax(l_c.reshape(-1, 256), dim=-1)
                kld = float((log_p_qat.exp() * (log_p_qat - log_p_c)).sum(-1).clamp(min=0.0).mean().item())
                t1_ag = float((l_qat_dec.argmax(-1) == l_c.argmax(-1)).float().mean().item())
                row = {
                    "context_length": T_total,
                    "method": mode_label,
                    "gpu_state_bytes": mgr.telemetry.persistent_total_bytes,
                    "system_ram_bytes": mgr.telemetry.system_ram_bytes,
                    "pcie_bytes": mgr.telemetry.pcie_h2d_bytes + mgr.telemetry.pcie_d2h_bytes,
                    "peak_vram_bytes": peak_c,
                    "decode_tps": decode_len / max(dt_c, 1e-9),
                    "decode_bpc": ce_c / math.log(2.0),
                    "kld_vs_qat": kld,
                    "top1_vs_qat": t1_ag,
                }
                ram_rows.append(row)
                print(
                    f"  [T={T_total:4d}] {mode_label:30s} | GPU={row['gpu_state_bytes']/1024:5.1f}KB | "
                    f"RAM={row['system_ram_bytes']/1024:6.1f}KB | Dec_BPC={row['decode_bpc']:.4f} | "
                    f"KLD={kld:.4f} | Top1={t1_ag*100:5.1f}% | {row['decode_tps']:.0f} tok/s",
                    flush=True,
                )

    # Merge into cotrain_lm_results.json
    res_path = RESULTS_DIR / "cotrain_lm_results.json"
    master = json.loads(res_path.read_text(encoding="utf-8"))
    master["suite_a_t256"]["DS_LM_DecoupledCoTrain_T256"] = sum_t256
    master["suite_b_t512_training"]["DS_LM_DecoupledCoTrain_T512"] = sum_t512
    master["suite_b_multilength_scaling"]["length_bpc"].update(eval_res["length_bpc"])
    master["suite_b_multilength_scaling"]["position_buckets_T2048"].update(eval_res["position_buckets_T2048"])
    master["suite_c_system_ram_inference"].extend(ram_rows)
    master["decoupled_vs_shared_key_analysis"] = {
        "decoupled_gate_stats": dec_gate_stats,
        "shared_key_eff_rank": sh_key_ranks,
    }
    res_path.write_text(json.dumps(master, indent=2), encoding="utf-8")
    print(f"\nMerged Decoupled-QK Co-Training results into {res_path}", flush=True)


if __name__ == "__main__":
    main()
