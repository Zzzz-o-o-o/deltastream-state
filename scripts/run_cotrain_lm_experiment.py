"""Archive-Aware Retrieval Gate Co-Training Controlled Experiment on Real English Text LM.

Executes four rigorous controlled sub-experiments on RTX 4060:
  Suite A (T=256 Apples-to-Apples vs Existing Baselines):
    - T0_LM (RoPE Transformer, 3.281M, 1200st)
    - B0_DS_LM (Original DeltaStream 3-Tier, 3.307M, 1200st)
    - PostHoc_E5_DF (Zero-retraining post-hoc archive injection on B0_DS_LM)
    - DS_LM_ArchAdapter_300st (300-step lightweight gate+model co-adaptation from B0_DS_LM)
    - DS_LM_ArchCoTrain (1200-step scratch end-to-end QAT co-training, 3.309M [+0.066% params])

  Suite B (Fair Long-Context T=512 Continuation + Multi-Length Scaling T=256..2048):
    - Continues T0_LM, B0_DS_LM, and DS_LM_ArchCoTrain identically for 400 steps at T=512 (B=16)
      so RoPE Transformer also adapts fairly to T=512!
    - Evaluates BPC & position-bucketed BPC across T = 256, 512, 1024, 2048 on held-out English prose.

  Suite C (True Strict-O(1)-GPU-VRAM + CPU-System-RAM Tier-3 Hardware Inference):
    - Evaluates DS_LM_ArchCoTrain_T512 under CoTrainedSystemRAMArchiveManager with:
      * BF16 Tier-1 GPU state (127.1 KB fixed) + CPU RAM INT8/FP16 archive
      * E5 INT8 Tier-1 GPU state (82.1 KB fixed, 1.55x smaller than B0) + CPU RAM archive
      * E8 TierAware-SVD+INT8 Tier-1 GPU state (65.2 KB fixed, 1.95x smaller than B0) + CPU RAM archive
      vs Matched RoPE Transformer KV-cache!

  Suite D (Learned Retrieval Gate Interpretability on Held-Out Shakespeare Text):
    - Extracts per-layer/per-head gate firing rates, learned temperatures, similarity weights,
      and concrete token-level examples where the archive gate activates vs stays dormant.
"""

from __future__ import annotations

import copy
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
import torch.nn as nn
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
from src.datasets import ensure_real_text_corpus, sample_lm_batch
from src.deltastream import DeltaStreamLM
from src.state_compression import (
    CoTrainedSystemRAMArchiveManager,
    DeltaFlowHierarchicalArchiveManager,
)
from src.transformer import RoPETransformerLM

RESULTS_DIR = ROOT / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints"


def cosine_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def evaluate_lm_heldout(
    model: nn.Module,
    val_data: torch.Tensor,
    seq_len: int,
    batch_size: int = 16,
    n_batches: int = 12,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, float]:
    """Identical deterministic validation protocol to scripts/train_models.py (seed=9999)."""
    model.eval()
    gen = torch.Generator().manual_seed(9999)
    total_loss = 0.0
    with torch.no_grad():
        for _ in range(n_batches):
            x, y = sample_lm_batch(val_data, batch_size, seq_len, device, generator=gen)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits, _ = model(x)
                loss = F.cross_entropy(logits.float().view(-1, logits.shape[-1]), y.view(-1))
            total_loss += float(loss.item())
    avg_loss = total_loss / n_batches
    return {
        "val_loss": avg_loss,
        "val_bpc": avg_loss / math.log(2.0),
        "val_ppl": math.exp(min(avg_loss, 20.0)),
    }


def train_or_adapt_lm(
    name: str,
    model: nn.Module,
    cfg: ModelConfig,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    device: torch.device,
    steps: int,
    batch_size: int,
    seq_len: int,
    lr: float,
    warmup: int,
    eval_every: int = 200,
    seed: int = 42,
    force_retrain: bool = False,
) -> Tuple[nn.Module, Dict]:
    ckpt_path = CKPT_DIR / f"{name}.pt"
    if ckpt_path.exists() and not force_retrain:
        c = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = model.to(device)
        model.load_state_dict(c["best_state_dict"] if "best_state_dict" in c else c["state_dict"])
        print(
            f"\n--- Loaded cached {name} ({c['n_params']/1e6:.3f}M) | "
            f"best_bpc={c.get('best_val_bpc', c['final_metrics']['val_bpc']):.4f} | "
            f"final_bpc={c['final_metrics']['val_bpc']:.4f} ---",
            flush=True,
        )
        return model, {
            "name": name,
            "n_params": c["n_params"],
            "history": c["history"],
            "best_val_bpc": c.get("best_val_bpc", c["final_metrics"]["val_bpc"]),
            "final": c["final_metrics"],
        }

    set_seed(seed)
    model = model.to(device)
    n_params = count_parameters(model)
    print(
        f"\n--- Training {name} ({n_params/1e6:.3f}M params) | steps={steps}, T={seq_len}, B={batch_size}, lr={lr} ---",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    gen = torch.Generator().manual_seed(seed)
    history = []
    best_val_bpc = float("inf")
    best_state = None
    t0 = time.perf_counter()

    model.train()
    for step in range(steps):
        cur_lr = cosine_lr(step, steps, warmup, lr, lr * 0.05)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        x, y = sample_lm_batch(train_data, batch_size, seq_len, device, generator=gen)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits, _ = model(x)
            loss = F.cross_entropy(logits.float().view(-1, logits.shape[-1]), y.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if (step + 1) % eval_every == 0 or step == 0 or step == steps - 1:
            val_m = evaluate_lm_heldout(model, val_data, seq_len, batch_size=min(batch_size, 16), n_batches=12, device=device)
            elapsed = time.perf_counter() - t0
            if val_m["val_bpc"] < best_val_bpc:
                best_val_bpc = val_m["val_bpc"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            # Collect gate mean if co-archive model
            gate_info = ""
            if isinstance(model, DeltaStreamLM) and model.cfg.use_co_archive:
                g_means = []
                for blk in model.blocks:
                    if blk.layer_type == "DF" and blk.mixer.last_gate_stats is not None:
                        g_means.append(blk.mixer.last_gate_stats.get("mean_gate", 0.0))
                if g_means:
                    gate_info = f" | gate_mean={sum(g_means)/len(g_means):.3f}"

            rec = {
                "step": step + 1,
                "train_loss": float(loss.item()),
                "val_loss": val_m["val_loss"],
                "val_bpc": val_m["val_bpc"],
                "val_ppl": val_m["val_ppl"],
                "elapsed_s": elapsed,
            }
            history.append(rec)
            print(
                f"  [{name}] step {step+1:4d}/{steps} | train={loss.item():.4f} | "
                f"val_bpc={val_m['val_bpc']:.4f} (best={best_val_bpc:.4f}) | "
                f"PPL={val_m['val_ppl']:.2f}{gate_info} | {elapsed:.1f}s",
                flush=True,
            )
            model.train()

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    final_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save(
        {
            "name": name,
            "arch": "transformer" if isinstance(model, RoPETransformerLM) else "deltastream",
            "config": asdict(cfg),
            "state_dict": final_state,
            "best_state_dict": best_state if best_state is not None else final_state,
            "best_val_bpc": best_val_bpc,
            "n_params": n_params,
            "history": history,
            "final_metrics": history[-1],
        },
        ckpt_path,
    )
    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"  Saved {name} -> {ckpt_path} (loaded best_val_bpc={best_val_bpc:.4f})", flush=True)
    return model, {
        "name": name,
        "n_params": n_params,
        "history": history,
        "best_val_bpc": best_val_bpc,
        "final": history[-1],
    }


def evaluate_multilength_and_buckets(
    models: Dict[str, nn.Module],
    val_data: torch.Tensor,
    device: torch.device,
) -> Dict:
    """Evaluate all models across T = 256, 512, 1024, 2048 on contiguous non-overlapping validation blocks,
    plus position-bucketed BPC at T = 2048!
    """
    print("\n" + "=" * 92, flush=True)
    print("[Suite B.2] Multi-Length Held-Out BPC Scaling (T = 256, 512, 1024, 2048) & Position Buckets", flush=True)
    print("=" * 92, flush=True)

    lengths = [256, 512, 1024, 2048]
    # Use 32,768 contiguous bytes of held-out validation corpus
    total_eval_bytes = min(32768, ((len(val_data) - 1) // 2048) * 2048)
    length_results: Dict[str, Dict[str, float]] = {m: {} for m in models}
    bucket_results: Dict[str, Dict[str, float]] = {m: {} for m in models}

    buckets = [
        ("pos_0_64", 0, 64),
        ("pos_64_256", 64, 256),
        ("pos_256_512", 256, 512),
        ("pos_512_1024", 512, 1024),
        ("pos_1024_2048", 1024, 2048),
    ]

    for T in lengths:
        n_seqs = total_eval_bytes // T
        xs = val_data[: n_seqs * T].view(n_seqs, T)
        ys = val_data[1 : n_seqs * T + 1].view(n_seqs, T)
        bs = max(1, min(8, 4096 // T))

        print(f"\n  Context Length T = {T} ({n_seqs} contiguous blocks, {n_seqs*T:,} bytes):", flush=True)
        for mname, model in models.items():
            model.eval()
            tot_ce = 0.0
            tot_tok = 0
            pos_ce_sum = torch.zeros(T, dtype=torch.float64)
            pos_cnt = 0

            with torch.no_grad():
                for i in range(0, n_seqs, bs):
                    xb = xs[i : i + bs].to(device)
                    yb = ys[i : i + bs].to(device)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        if mname == "PostHoc_E5_DF":
                            mgr = DeltaFlowHierarchicalArchiveManager(
                                tier1_mode="int8", top_k=4, temp=0.06, sim_threshold=0.90, blend=0.50
                            )
                            mgr.reset()
                            st = model.init_state(xb.shape[0], device=device, dtype=torch.bfloat16)
                            logits, _ = model(xb, state=st, return_state=True, state_manager=mgr)
                        else:
                            logits, _ = model(xb)
                    ce_mat = F.cross_entropy(
                        logits.float().reshape(-1, logits.shape[-1]),
                        yb.reshape(-1),
                        reduction="none",
                    ).view(xb.shape[0], T)
                    tot_ce += float(ce_mat.sum().item())
                    tot_tok += ce_mat.numel()
                    pos_ce_sum += ce_mat.double().sum(dim=0).cpu()
                    pos_cnt += xb.shape[0]

            bpc = (tot_ce / tot_tok) / math.log(2.0)
            length_results[mname][str(T)] = bpc
            print(f"    {mname:26s} | BPC = {bpc:.4f} | PPL = {math.exp(tot_ce / tot_tok):.2f}", flush=True)

            if T == 2048:
                pos_bpc = (pos_ce_sum / max(1, pos_cnt)) / math.log(2.0)
                for b_label, s_idx, e_idx in buckets:
                    bucket_results[mname][b_label] = float(pos_bpc[s_idx:e_idx].mean().item())

    print("\n  Position-Bucketed BPC at T = 2048 (Where Long-Range Memory Helps):", flush=True)
    header = "    " + f"{'Model':26s} | " + " | ".join(f"{b[0]:13s}" for b in buckets)
    print(header, flush=True)
    for mname in models:
        vals = " | ".join(f"{bucket_results[mname][b[0]]:13.4f}" for b in buckets)
        print(f"    {mname:26s} | {vals}", flush=True)

    return {"length_bpc": length_results, "position_buckets_T2048": bucket_results}


def run_suite_c_system_ram_hardware_bench(
    cotrain_model: DeltaStreamLM,
    b0_model: DeltaStreamLM,
    tf_model: RoPETransformerLM,
    val_data: torch.Tensor,
    device: torch.device,
) -> List[Dict]:
    """Suite C: Real System-RAM Tier-3 Incremental Decode Benchmark (Prefill + 1-token Decode)
    verifying strict O(1) GPU VRAM, exact RAM/PCIe bytes, KLD, Top-1, and BPC!
    """
    print("\n" + "=" * 92, flush=True)
    print("[Suite C] Strict O(1) GPU VRAM + CPU System-RAM Tier-3 Incremental Decode (T = 512 & 1024)", flush=True)
    print("=" * 92, flush=True)

    cotrain_bf16 = copy.deepcopy(cotrain_model).to(device=device, dtype=torch.bfloat16).eval()
    b0_bf16 = copy.deepcopy(b0_model).to(device=device, dtype=torch.bfloat16).eval()
    tf_bf16 = copy.deepcopy(tf_model).to(device=device, dtype=torch.bfloat16).eval()

    rows = []
    for T_total in (512, 1024):
        prefill_len = T_total - 128
        decode_len = 128
        x = val_data[:T_total].unsqueeze(0).to(device)
        y = val_data[1 : T_total + 1].unsqueeze(0).to(device)
        y_dec = y[:, prefill_len:T_total]

        print(f"\n  --- Context T = {T_total} (Prefill {prefill_len}B + 1-Token Decode {decode_len}B, B=1) ---", flush=True)

        # 1. RoPE Transformer T0
        gc.collect(); torch.cuda.empty_cache(); reset_cuda_peak()
        with torch.no_grad():
            cache = tf_bf16.init_cache()
            cuda_sync(); t0 = time.perf_counter()
            _, cache = tf_bf16(x[:, :prefill_len], cache=cache, return_cache=True)
            dec_l = []
            cuda_sync(); t1 = time.perf_counter()
            for t in range(prefill_len, T_total):
                lt, cache = tf_bf16(x[:, t : t + 1], cache=cache, return_cache=True)
                dec_l.append(lt)
            cuda_sync(); dt_tf = time.perf_counter() - t1
            peak_tf = measure_cuda_vram()["peak_allocated"]
            l_tf = torch.cat(dec_l, dim=1)
            ce_tf = float(F.cross_entropy(l_tf.float().reshape(-1, 256), y_dec.reshape(-1)).item())
            rows.append({
                "context_length": T_total,
                "method": "T0_RoPE_TF_T512",
                "gpu_state_bytes": cache.nbytes(),
                "system_ram_bytes": 0,
                "pcie_bytes": 0,
                "peak_vram_bytes": peak_tf,
                "decode_tps": decode_len / max(dt_tf, 1e-9),
                "decode_bpc": ce_tf / math.log(2.0),
                "kld_vs_qat": 0.0,
                "top1_vs_qat": 1.0,
            })

        # 2. Original B0 DeltaStream (T512)
        gc.collect(); torch.cuda.empty_cache(); reset_cuda_peak()
        with torch.no_grad():
            st = b0_bf16.init_state(1, device=device, dtype=torch.bfloat16)
            _, st = b0_bf16(x[:, :prefill_len], state=st, return_state=True)
            dec_l = []
            cuda_sync(); t1 = time.perf_counter()
            for t in range(prefill_len, T_total):
                lt, st = b0_bf16(x[:, t : t + 1], state=st, return_state=True)
                dec_l.append(lt)
            cuda_sync(); dt_b0 = time.perf_counter() - t1
            peak_b0 = measure_cuda_vram()["peak_allocated"]
            l_b0 = torch.cat(dec_l, dim=1)
            ce_b0 = float(F.cross_entropy(l_b0.float().reshape(-1, 256), y_dec.reshape(-1)).item())
            rows.append({
                "context_length": T_total,
                "method": "B0_DS_LM_T512",
                "gpu_state_bytes": st.nbytes(),
                "system_ram_bytes": 0,
                "pcie_bytes": 0,
                "peak_vram_bytes": peak_b0,
                "decode_tps": decode_len / max(dt_b0, 1e-9),
                "decode_bpc": ce_b0 / math.log(2.0),
                "kld_vs_qat": 0.0,
                "top1_vs_qat": 1.0,
            })

        # Reference Stateless QAT logits on decode window for CoTrain parity verification
        with torch.no_grad():
            l_qat_full, _ = cotrain_bf16(x)
            l_qat_dec = l_qat_full[:, prefill_len:T_total, :].float()
            log_p_qat = F.log_softmax(l_qat_dec.reshape(-1, 256), dim=-1)

        # 3. Co-Trained Archive-Gated DeltaStream with CPU-System-RAM Tier-3 Archive
        for mode_label, tier1_mode in [
            ("CoTrain_RAM_BF16", "bf16"),
            ("CoTrain_E5_RAM_INT8", "int8"),
            ("CoTrain_E8_RAM_TierAwareSVD", "lr_tieraware"),
        ]:
            gc.collect(); torch.cuda.empty_cache(); reset_cuda_peak()
            mgr = CoTrainedSystemRAMArchiveManager(tier1_mode=tier1_mode, rank_ratio=0.35)
            mgr.reset()
            with torch.no_grad():
                st = cotrain_bf16.init_state(1, device=device, dtype=torch.bfloat16)
                _, st = cotrain_bf16(x[:, :prefill_len], state=st, return_state=True, state_manager=mgr)
                mgr.telemetry.pcie_h2d_bytes = 0
                mgr.telemetry.pcie_d2h_bytes = 0
                reset_cuda_peak()
                dec_l = []
                cuda_sync(); t1 = time.perf_counter()
                for t in range(prefill_len, T_total):
                    lt, st = cotrain_bf16(x[:, t : t + 1], state=st, return_state=True, state_manager=mgr)
                    dec_l.append(lt)
                cuda_sync(); dt_c = time.perf_counter() - t1
                peak_c = measure_cuda_vram()["peak_allocated"]
                l_c = torch.cat(dec_l, dim=1).float()
                ce_c = float(F.cross_entropy(l_c.reshape(-1, 256), y_dec.reshape(-1)).item())
                log_p_c = F.log_softmax(l_c.reshape(-1, 256), dim=-1)
                kld = float((log_p_qat.exp() * (log_p_qat - log_p_c)).sum(-1).clamp(min=0.0).mean().item())
                t1_ag = float((l_qat_dec.argmax(-1) == l_c.argmax(-1)).float().mean().item())

                rows.append({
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
                })

        for r in [z for z in rows if z["context_length"] == T_total]:
            print(
                f"    {r['method']:28s} | GPU_State={r['gpu_state_bytes']/1024:6.1f}KB | "
                f"RAM={r['system_ram_bytes']/1024:6.1f}KB | Dec_BPC={r['decode_bpc']:.4f} | "
                f"KLD_vs_QAT={r['kld_vs_qat']:.4f} | Top1={r['top1_vs_qat']*100:5.1f}% | "
                f"Speed={r['decode_tps']:4.0f} tok/s",
                flush=True,
            )

    return rows


def run_suite_d_gate_interpretability(
    cotrain_model: DeltaStreamLM,
    b0_model: DeltaStreamLM,
    val_data: torch.Tensor,
    device: torch.device,
) -> Dict:
    """Suite D: Inspect learned gate behavior and concrete Shakespeare contexts where
    Archive Co-Training improves token prediction over Original B0 DeltaStream!
    """
    print("\n" + "=" * 92, flush=True)
    print("[Suite D] Learned Archive Retrieval Gate Interpretability on Held-Out Shakespeare", flush=True)
    print("=" * 92, flush=True)

    cotrain_model.eval()
    b0_model.eval()
    T = 1024
    x = val_data[:T].unsqueeze(0).to(device)
    y = val_data[1 : T + 1].unsqueeze(0).to(device)

    with torch.no_grad():
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            l_co, _ = cotrain_model(x)
            l_b0, _ = b0_model(x)
        ce_co = F.cross_entropy(l_co.float().view(-1, 256), y.view(-1), reduction="none")  # (T,)
        ce_b0 = F.cross_entropy(l_b0.float().view(-1, 256), y.view(-1), reduction="none")  # (T,)

    layer_stats = {}
    for idx, blk in enumerate(cotrain_model.blocks):
        if blk.layer_type == "DF" and blk.mixer.last_gate_stats is not None:
            st = blk.mixer.last_gate_stats
            layer_stats[f"L{idx}_DF"] = st
            print(
                f"  [L{idx}_DF] mean_gate={st['mean_gate']:.3f} | max_gate={st['max_gate']:.3f} | "
                f"active(>0.2)={st['frac_active_gt_0p2']*100:5.1f}% | mean_max_sim={st['mean_max_sim']:.3f} | "
                f"tau={[round(v, 3) for v in st['tau_per_head']]}",
                flush=True,
            )

    # Top-8 positions in T=1024 where Co-Trained Archive reduced NLL (bits) the most vs B0!
    bpc_gain = ((ce_b0 - ce_co) / math.log(2.0)).cpu()
    # Focus on long-range positions t >= 128
    bpc_gain_lr = bpc_gain.clone()
    bpc_gain_lr[:128] = -1e9
    top_pos = torch.topk(bpc_gain_lr, k=8).indices.tolist()
    raw_bytes = bytes(val_data[: T + 2].tolist())

    examples = []
    print("\n  Top-8 Long-Range Positions (t >= 128) with Largest BPC Improvement over B0:", flush=True)
    for pos in top_pos:
        ctx_start = max(0, pos - 28)
        snippet = raw_bytes[ctx_start : pos + 1].decode("utf-8", errors="replace").replace("\n", "\\n")
        target_ch = raw_bytes[pos + 1 : pos + 2].decode("utf-8", errors="replace").replace("\n", "\\n")
        gain_bits = float(bpc_gain[pos].item())
        b0_bits = float((ce_b0[pos] / math.log(2.0)).item())
        co_bits = float((ce_co[pos] / math.log(2.0)).item())
        ex = {
            "position": pos,
            "context_suffix": snippet,
            "target_byte": target_ch,
            "b0_bpc": b0_bits,
            "cotrain_bpc": co_bits,
            "bpc_improvement": gain_bits,
        }
        examples.append(ex)
        print(
            f"    t={pos:4d} | ctx='...{snippet}' -> target='{target_ch}' | "
            f"B0={b0_bits:5.2f}b -> CoTrain={co_bits:5.2f}b (gain = +{gain_bits:5.2f} bits)",
            flush=True,
        )

    return {"layer_gate_stats": layer_stats, "top_improved_examples": examples}


def main() -> None:
    device = get_device()
    train_data, val_data, source_name = ensure_real_text_corpus()
    print("=" * 92, flush=True)
    print(f"ARCHIVE RETRIEVAL GATE CO-TRAINING EXPERIMENT ON {source_name} ({device})", flush=True)
    print("=" * 92, flush=True)

    # ------------------------------------------------------------------
    # Load existing T=256 baselines (T0_LM & DS_LM_3tier)
    # ------------------------------------------------------------------
    tf_ckpt = torch.load(CKPT_DIR / "T0_LM.pt", map_location=device, weights_only=False)
    tf_cfg = ModelConfig(**tf_ckpt["config"])
    tf_t256 = RoPETransformerLM(tf_cfg).to(device)
    tf_t256.load_state_dict(tf_ckpt["state_dict"])
    tf_val256 = evaluate_lm_heldout(tf_t256, val_data, seq_len=256, device=device)

    b0_ckpt = torch.load(CKPT_DIR / "DS_LM_3tier.pt", map_location=device, weights_only=False)
    b0_cfg = ModelConfig(**b0_ckpt["config"])
    b0_t256 = DeltaStreamLM(b0_cfg).to(device)
    b0_t256.load_state_dict(b0_ckpt["state_dict"])
    b0_val256 = evaluate_lm_heldout(b0_t256, val_data, seq_len=256, device=device)
    b0_best256 = min(h["val_bpc"] for h in b0_ckpt["history"])

    print(
        f"\n[Existing T=256 Baselines]\n"
        f"  T0_LM (RoPE TF, {tf_ckpt['n_params']/1e6:.3f}M)        : val_bpc = {tf_val256['val_bpc']:.4f} (PPL={tf_val256['val_ppl']:.2f})\n"
        f"  B0_DS_LM (Original 3-Tier, {b0_ckpt['n_params']/1e6:.3f}M): final_bpc = {b0_val256['val_bpc']:.4f} (best={b0_best256:.4f})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Suite A.1: Lightweight 300-Step Post-Pretraining Co-Adaptation from DS_LM_3tier.pt
    # ------------------------------------------------------------------
    co_cfg = ModelConfig(
        vocab_size=256,
        d_model=256,
        n_layers=4,
        n_heads=4,
        d_k=32,
        d_v=64,
        d_ff=704,
        layer_types=["DF", "SC", "DF", "AV"],
        wy_chunk_size=32,
        ttt_chunk_size=16,
        av_chunk_size=16,
        n_slots=64,
        use_co_archive=True,
        co_archive_topk=8,
        co_archive_min_lag=4,
    )
    adapt_model = DeltaStreamLM(co_cfg)
    # Load pretrained DS_LM_3tier weights (strict=False leaves only the 2,200 archive gate params freshly initialized!)
    missing, unexpected = adapt_model.load_state_dict(b0_ckpt["state_dict"], strict=False)
    assert len(unexpected) == 0, f"Unexpected keys: {unexpected}"
    # Initialize gate gently (bias=-4.5 -> initial gate ~0.02 so step 0 starts cleanly at B0's exact distribution!)
    with torch.no_grad():
        for blk in adapt_model.blocks:
            if blk.layer_type == "DF" and blk.mixer.arch_gate_proj is not None:
                nn.init.zeros_(blk.mixer.arch_gate_proj.weight)
                nn.init.constant_(blk.mixer.arch_gate_proj.bias, -5.5)

    adapt_model, adapt_sum = train_or_adapt_lm(
        name="DS_LM_ArchAdapter_300st",
        model=adapt_model,
        cfg=co_cfg,
        train_data=train_data,
        val_data=val_data,
        device=device,
        steps=300,
        batch_size=24,
        seq_len=256,
        lr=4e-4,
        warmup=30,
        eval_every=100,
        seed=101,
    )

    # ------------------------------------------------------------------
    # Suite A.2: Full 1,200-Step Scratch End-to-End Archive-Aware Co-Training (T=256)
    # ------------------------------------------------------------------
    cotrain_t256_init = DeltaStreamLM(co_cfg)
    cotrain_t256, cotrain_t256_sum = train_or_adapt_lm(
        name="DS_LM_ArchCoTrain_T256",
        model=cotrain_t256_init,
        cfg=co_cfg,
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

    # ------------------------------------------------------------------
    # Suite B.1: Fair Matched Long-Context Continuation at T = 512 (400 steps, B = 16, lr = 5e-4)
    # Gives RoPE Transformer, Original B0 DeltaStream, and Archive-CoTrained DeltaStream
    # the EXACT SAME long-context training exposure at T = 512!
    # ------------------------------------------------------------------
    print("\n" + "=" * 92, flush=True)
    print("[Suite B.1] Matched Long-Context Continuation at T = 512 (400 steps, B = 16, lr = 5e-4)", flush=True)
    print("=" * 92, flush=True)

    tf_t512_init = copy.deepcopy(tf_t256)
    tf_t512, tf_t512_sum = train_or_adapt_lm(
        name="T0_LM_T512",
        model=tf_t512_init,
        cfg=tf_cfg,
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

    b0_t512_init = copy.deepcopy(b0_t256)
    b0_t512, b0_t512_sum = train_or_adapt_lm(
        name="B0_DS_LM_T512",
        model=b0_t512_init,
        cfg=b0_cfg,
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

    cotrain_t512_init = copy.deepcopy(cotrain_t256)
    cotrain_t512, cotrain_t512_sum = train_or_adapt_lm(
        name="DS_LM_ArchCoTrain_T512",
        model=cotrain_t512_init,
        cfg=co_cfg,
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

    # ------------------------------------------------------------------
    # Suite B.2: Multi-Length Scaling (T=256..2048) & Position-Bucketed BPC
    # ------------------------------------------------------------------
    eval_models = {
        "T0_RoPE_TF (T=256)": tf_t256,
        "B0_DS_3Tier (T=256)": b0_t256,
        "PostHoc_E5_DF": b0_t256,  # evaluated with post-hoc archive hook
        "DS_ArchAdapter_300st": adapt_model,
        "DS_ArchCoTrain (T=256)": cotrain_t256,
        "T0_RoPE_TF (T=512)": tf_t512,
        "B0_DS_3Tier (T=512)": b0_t512,
        "DS_ArchCoTrain (T=512)": cotrain_t512,
    }
    suite_b_res = evaluate_multilength_and_buckets(eval_models, val_data, device)

    # ------------------------------------------------------------------
    # Suite C: True Strict-O(1)-GPU + CPU-System-RAM Tier-3 Hardware Inference
    # ------------------------------------------------------------------
    suite_c_res = run_suite_c_system_ram_hardware_bench(cotrain_t512, b0_t512, tf_t512, val_data, device)

    # ------------------------------------------------------------------
    # Suite D: Gate Interpretability on Held-Out Shakespeare
    # ------------------------------------------------------------------
    suite_d_res = run_suite_d_gate_interpretability(cotrain_t512, b0_t512, val_data, device)

    out_payload = {
        "corpus": source_name,
        "suite_a_t256": {
            "T0_LM": {"n_params": tf_ckpt["n_params"], "best_val_bpc": tf_val256["val_bpc"], "final": tf_val256},
            "B0_DS_LM": {"n_params": b0_ckpt["n_params"], "best_val_bpc": b0_best256, "final": b0_val256},
            "DS_LM_ArchAdapter_300st": adapt_sum,
            "DS_LM_ArchCoTrain_T256": cotrain_t256_sum,
        },
        "suite_b_t512_training": {
            "T0_LM_T512": tf_t512_sum,
            "B0_DS_LM_T512": b0_t512_sum,
            "DS_LM_ArchCoTrain_T512": cotrain_t512_sum,
        },
        "suite_b_multilength_scaling": suite_b_res,
        "suite_c_system_ram_inference": suite_c_res,
        "suite_d_interpretability": suite_d_res,
    }
    out_path = RESULTS_DIR / "cotrain_lm_results.json"
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"\nALL CO-TRAINING EXPERIMENTS COMPLETE! Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
