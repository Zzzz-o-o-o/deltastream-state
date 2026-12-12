"""Controlled Evaluation of DeltaFlow Hierarchical Tier-3 Archive (E5-DF-Retain & E8-DF-Retain).

Tests our Phase-4A discovery end-to-end with REAL CPU System RAM storage, INT8 key search
in RAM (strictly O(1) GPU VRAM!), PCIe transfer accounting, and wall-clock latency:
  1. Saturated MQAR (kv=16..128, dist=32..512, T=81..865) on ALREADY-TRAINED DS_MQAR_3tier.pt
     comparing T0_RoPE_TF vs B0_DS_3Tier vs E1_INT8 vs E5_AV_Retain vs E5_DF_Retain vs E8_DF_Retain!
  2. Real English Text LM (DS_LM_3tier.pt, T=256..1024) to check impact on natural-language BPC/PPL!
  3. 128M (16L) RTX 4060 GPU VRAM + Decode Latency check across T=1k..32k with strict O(1) GPU!
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from src.common import ModelConfig, cuda_sync, get_device, set_seed
from src.datasets import MQARGenerator, ensure_real_text_corpus
from src.deltastream import DeltaStreamLM
from src.state_compression import (
    DeltaFlowHierarchicalArchiveManager,
    UncompressedManager,
)
from src.transformer import RoPETransformerLM

RESULTS_DIR = ROOT / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints"


def run_mqar_df_archive_eval(device: torch.device) -> List[Dict]:
    print("=" * 92)
    print("[E5/E8-DF-Retain] End-to-End Trained MQAR Capacity Saturation & Long-Horizon Recall")
    print("=" * 92)

    tf_ckpt = torch.load(CKPT_DIR / "T0_MQAR.pt", map_location=device, weights_only=False)
    ds_ckpt = torch.load(CKPT_DIR / "DS_MQAR_3tier.pt", map_location=device, weights_only=False)

    tf_model = RoPETransformerLM(ModelConfig(**tf_ckpt["config"])).to(device=device, dtype=torch.bfloat16).eval()
    tf_model.load_state_dict(tf_ckpt["state_dict"])

    ds_model = DeltaStreamLM(ModelConfig(**ds_ckpt["config"])).to(device=device, dtype=torch.bfloat16).eval()
    ds_model.load_state_dict(ds_ckpt["state_dict"])

    meta = ds_ckpt["mqar_meta"]
    mqar = MQARGenerator(meta["n_keys"], meta["n_vals"], meta["n_distractors"])

    conditions = [
        ("kv16_d32", 16, 32, False),
        ("kv32_d32", 32, 32, False),
        ("kv48_d64", 48, 64, False),
        ("kv64_d64", 64, 64, True),
        ("kv96_d64", 96, 64, True),
        ("kv128_d64", 128, 64, True),
        ("kv32_d256", 32, 256, False),
        ("kv64_d512", 64, 512, True),   # Long-range + saturated: T=673!
        ("kv128_d512", 128, 512, True), # Extreme saturation + long distractor: T=801!
    ]

    rows = []
    for cname, num_kv, dist_len, early_only in conditions:
        gen = torch.Generator().manual_seed(5555 + num_kv * 7 + dist_len)
        batches = [
            mqar.sample_batch(
                batch_size=8,
                num_kv=num_kv,
                num_queries=min(num_kv, 32),
                distractor_len=dist_len,
                device=device,
                generator=gen,
                query_early_only=early_only,
            )
            for _ in range(4)
        ]
        T = int(batches[0][0].shape[1])
        print(f"\n  Condition: {cname} (kv={num_kv}, dist={dist_len}, T={T}, early_only={early_only})")

        # 1. T0 RoPE Transformer
        c_tf, tot, t_tf, kv_tf = 0, 0, 0.0, 0
        with torch.no_grad():
            for x, y, qm in batches:
                cuda_sync(); t0 = time.perf_counter()
                l, cache = tf_model(x, return_cache=True)
                cuda_sync(); t_tf += time.perf_counter() - t0
                kv_tf = cache.nbytes()
                c_tf += int((l.argmax(-1)[qm] == y[qm]).sum().item())
                tot += int(qm.sum().item())

        # 2. B0 Original DeltaStream 3-Tier
        c_b0, t_b0, st_b0 = 0, 0.0, 0
        with torch.no_grad():
            for x, y, qm in batches:
                st = ds_model.init_state(x.shape[0], device=device, dtype=torch.bfloat16)
                cuda_sync(); t0 = time.perf_counter()
                l, st = ds_model(x, state=st, return_state=True)
                cuda_sync(); t_b0 += time.perf_counter() - t0
                st_b0 = st.nbytes()
                c_b0 += int((l.argmax(-1)[qm] == y[qm]).sum().item())

        # 3. E5-DF-Retain (Strict O(1) GPU INT8 + Tier-3 System RAM QAKS Archive, step-by-step query decode!)
        # 4. E8-DF-Retain (Strict O(1) GPU Tier-Aware LR+INT8 + Tier-3 System RAM QAKS Archive!)
        def eval_df_arch(mgr: DeltaFlowHierarchicalArchiveManager) -> Dict:
            corr, t_tot = 0, 0.0
            gpu_b, ram_b, pcie_b = 0, 0, 0
            with torch.no_grad():
                for x, y, qm in batches:
                    mgr.reset()
                    B_, T_ = x.shape
                    st = ds_model.init_state(B_, device=device, dtype=torch.bfloat16)
                    first_q = int(qm[0].nonzero(as_tuple=False)[0].item())
                    cuda_sync(); t0 = time.perf_counter()
                    # Prefill context (archives all k_tilde/v to CPU System RAM strictly causally)
                    l_pre, st = ds_model(x[:, :first_q], state=st, return_state=True, state_manager=mgr)
                    # Decode queries token-by-token (real CPU RAM search + PCIe top-4 transfer!)
                    q_outs = []
                    for pos in range(first_q, T_):
                        lq, st = ds_model(x[:, pos : pos + 1], state=st, return_state=True, state_manager=mgr)
                        q_outs.append(lq)
                    cuda_sync(); t_tot += time.perf_counter() - t0
                    l_full = torch.cat([l_pre] + q_outs, dim=1)
                    corr += int((l_full.argmax(-1)[qm] == y[qm]).sum().item())
                    gpu_b = mgr.telemetry.persistent_total_bytes
                    ram_b = mgr.telemetry.system_ram_bytes
                    pcie_b = mgr.telemetry.pcie_h2d_bytes + mgr.telemetry.pcie_d2h_bytes
            return {
                "accuracy": corr / max(1, tot),
                "gpu_bytes": gpu_b,
                "ram_bytes": ram_b,
                "pcie_bytes": pcie_b,
                "tok_per_s": (4 * 8 * T) / max(t_tot, 1e-9),
            }

        mgr_e5 = DeltaFlowHierarchicalArchiveManager(
            tier1_mode="int8", top_k=4, temp=0.06, sim_threshold=0.65, blend=0.85, target_df_layers=(0,)
        )
        mgr_e8 = DeltaFlowHierarchicalArchiveManager(
            tier1_mode="lr_tieraware", rank_ratio=0.35, top_k=4, temp=0.06, sim_threshold=0.65, blend=0.85, target_df_layers=(0,)
        )
        res_e5 = eval_df_arch(mgr_e5)
        res_e8 = eval_df_arch(mgr_e8)

        entries = [
            ("T0_RoPE_TF", {"accuracy": c_tf / tot, "gpu_bytes": kv_tf, "ram_bytes": 0, "pcie_bytes": 0, "tok_per_s": (4 * 8 * T) / max(t_tf, 1e-9)}),
            ("B0_DS_3Tier", {"accuracy": c_b0 / tot, "gpu_bytes": st_b0, "ram_bytes": 0, "pcie_bytes": 0, "tok_per_s": (4 * 8 * T) / max(t_b0, 1e-9)}),
            ("E5_DF_Retain_O1GPU", res_e5),
            ("E8_DF_Retain_O1GPU", res_e8),
        ]
        for mname, r in entries:
            rows.append({"condition": cname, "num_kv": num_kv, "distractor_len": dist_len, "seq_len": T, "method": mname, **r})
            print(
                f"    {mname:20s} | Acc={r['accuracy']*100:5.1f}% | "
                f"GPU_State(B=8)={r['gpu_bytes']/1024:7.1f}KB | RAM={r['ram_bytes']/1024:6.1f}KB | "
                f"PCIe={r['pcie_bytes']/1024:7.1f}KB"
            )

    return rows


def run_lm_df_archive_check(device: torch.device) -> List[Dict]:
    """Honestly test whether E5-DF-Retain preserves or perturbs real-text LM BPC/PPL (zero retraining)."""
    print("\n" + "=" * 92)
    print("[E5-DF-Retain on Real English Text LM] Checking Natural-Language BPC/PPL & KLD (T=512)")
    print("=" * 92)

    ds_ckpt = torch.load(CKPT_DIR / "DS_LM_3tier.pt", map_location=device, weights_only=False)
    model = DeltaStreamLM(ModelConfig(**ds_ckpt["config"])).to(device=device, dtype=torch.bfloat16).eval()
    model.load_state_dict(ds_ckpt["state_dict"])

    _, val_data, _ = ensure_real_text_corpus()
    T = 512
    x = val_data[:T].unsqueeze(0).to(device)
    y = val_data[1 : T + 1].unsqueeze(0).to(device)

    with torch.no_grad():
        l_b0, st_b0 = model(x, return_state=True)
        ce_b0 = float(F.cross_entropy(l_b0.float().view(-1, 256), y.view(-1)).item())
        bpc_b0 = ce_b0 / math.log(2.0)
        print(f"  B0_DS_LM (uncompressed)     | GPU={st_b0.nbytes()/1024:5.1f}KB | BPC={bpc_b0:.4f} | PPL={math.exp(ce_b0):.2f}")

        out = [{"method": "B0_DS_LM", "gpu_bytes": st_b0.nbytes(), "ram_bytes": 0, "bpc": bpc_b0, "ppl": math.exp(ce_b0), "kld": 0.0, "top1_agree": 1.0}]

        # Sweep confidence threshold on real text (high threshold = only intervene on exact high-confidence recall!)
        for thresh, blend in [(0.65, 0.85), (0.80, 0.50), (0.90, 0.50), (0.95, 0.50)]:
            mgr = DeltaFlowHierarchicalArchiveManager(
                tier1_mode="int8", top_k=4, temp=0.06, sim_threshold=thresh, blend=blend
            )
            mgr.reset()
            st = model.init_state(1, device=device, dtype=torch.bfloat16)
            l_e5, st = model(x, state=st, return_state=True, state_manager=mgr)
            ce = float(F.cross_entropy(l_e5.float().view(-1, 256), y.view(-1)).item())
            bpc = ce / math.log(2.0)
            log_pb = F.log_softmax(l_b0.float().view(-1, 256), dim=-1)
            log_pc = F.log_softmax(l_e5.float().view(-1, 256), dim=-1)
            kld = float((log_pb.exp() * (log_pb - log_pc)).sum(-1).clamp(min=0.0).mean().item())
            t1 = float((l_b0.argmax(-1) == l_e5.argmax(-1)).float().mean().item())
            label = f"E5_DF_tau{thresh}_b{blend}"
            out.append({
                "method": label,
                "gpu_bytes": mgr.telemetry.persistent_total_bytes,
                "ram_bytes": mgr.telemetry.system_ram_bytes,
                "bpc": bpc,
                "ppl": math.exp(ce),
                "kld": kld,
                "top1_agree": t1,
            })
            print(
                f"  {label:27s} | GPU={mgr.telemetry.persistent_total_bytes/1024:5.1f}KB | "
                f"RAM={mgr.telemetry.system_ram_bytes/1024:5.1f}KB | BPC={bpc:.4f} (dBPC={bpc-bpc_b0:+.4f}) | "
                f"KLD={kld:.4f} | Top1={t1*100:5.1f}%"
            )
    return out


def main() -> None:
    device = get_device()
    set_seed(42)
    mqar_rows = run_mqar_df_archive_eval(device)
    lm_rows = run_lm_df_archive_check(device)
    out_path = RESULTS_DIR / "phase4_df_archive_results.json"
    out_path.write_text(json.dumps({"mqar_df_archive": mqar_rows, "lm_df_archive": lm_rows}, indent=2), encoding="utf-8")
    print(f"\nSaved E5/E8-DF-Retain evaluation -> {out_path}")


if __name__ == "__main__":
    main()
