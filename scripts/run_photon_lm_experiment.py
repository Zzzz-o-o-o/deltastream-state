"""Controlled English Byte-LM Benchmark for Fujitsu PHOTON vs RoPE Transformer & DeltaStream.

Trains and evaluates three ~3.28-3.30M parameter PHOTON configurations under identical conditions
to T0_LM (3.281M), B0_DS_LM (3.307M), and DS_LM_DecoupledCoTrain (3.285M):
  1. PHOTON_4x4_a0   : (C1, C2) = (4, 4), alpha = 0.0 (Fujitsu Table 1 baseline)
  2. PHOTON_4x4_a0p3 : (C1, C2) = (4, 4), alpha = 0.3 (Fujitsu Section 3.2 / Appendix B.1 RecGen)
  3. PHOTON_2x2_a0p3 : (C1, C2) = (2, 2), alpha = 0.3 (Fujitsu Table 3 quality-oriented hierarchy)

Protocol:
  - Stage 1: 1,200 steps @ T=256, B=24, lr=2e-3, warmup=100, seed=42
  - Stage 2: 400 steps @ T=512, B=16, lr=5e-4, warmup=40, seed=512
  - Suite 1: Held-out validation BPC + Multi-length BPC (T=256, 512, 1024, 2048) + Position buckets
  - Suite 2: Within-meta-chunk byte-offset BPC profile (diagnosing parallel chunk lookahead vs local AR)
  - Suite 3: HierGen vs RecGen streaming BPC fidelity (quantifying alpha=0.0 vs alpha=0.3 on RecGen!)
  - Suite 4: Fujitsu PF (2048 in / 128 out) & DE (128 in / 2048 out) Throughput, KV/State Memory & TPM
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
from typing import Dict, List, Tuple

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
from src.photon import PhotonConfig, PhotonLM
from src.state_compression import CoTrainedSystemRAMArchiveManager, UncompressedManager
from src.transformer import RoPETransformerLM
from scripts.run_cotrain_lm_experiment import evaluate_multilength_and_buckets

RESULTS_DIR = ROOT / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints"


def cosine_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def evaluate_photon_heldout(
    model: PhotonLM,
    val_data: torch.Tensor,
    seq_len: int,
    batch_size: int = 16,
    n_batches: int = 12,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, float]:
    """Identical deterministic validation protocol (seed=9999) + recursive consistency telemetry."""
    model.eval()
    gen = torch.Generator().manual_seed(9999)
    total_ce = 0.0
    total_rec = 0.0
    total_cos = 0.0
    with torch.no_grad():
        for _ in range(n_batches):
            x, y = sample_lm_batch(val_data, batch_size, seq_len, device, generator=gen)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits, aux = model(x, return_aux=True)
                ce = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1))
            total_ce += float(ce.item())
            assert aux is not None
            total_rec += float(aux["rec_loss"].item())
            total_cos += float(aux["bottleneck_cosine_sim"].item())
    avg_ce = total_ce / n_batches
    return {
        "val_loss": avg_ce,
        "val_bpc": avg_ce / math.log(2.0),
        "val_ppl": math.exp(min(avg_ce, 20.0)),
        "val_rec_loss": total_rec / n_batches,
        "val_bottleneck_cos": total_cos / n_batches,
    }


def train_photon_lm(
    name: str,
    model: PhotonLM,
    cfg: PhotonConfig,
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
) -> Tuple[PhotonLM, Dict]:
    ckpt_path = CKPT_DIR / f"{name}.pt"
    if ckpt_path.exists() and not force_retrain:
        c = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = model.to(device)
        model.load_state_dict(c["best_state_dict"] if "best_state_dict" in c else c["state_dict"])
        print(
            f"\n--- Loaded cached {name} ({c['n_params']/1e6:.3f}M) | "
            f"best_bpc={c['best_val_bpc']:.4f} | rec_loss={c['final_metrics'].get('val_rec_loss', 0):.4f} ---",
            flush=True,
        )
        return model, {
            "name": name,
            "n_params": c["n_params"],
            "history": c["history"],
            "best_val_bpc": c["best_val_bpc"],
            "final": c["final_metrics"],
        }

    set_seed(seed)
    model = model.to(device)
    n_params = count_parameters(model)
    print(
        f"\n--- Training {name} ({n_params/1e6:.3f}M params, {cfg.c1}x{cfg.c2}, alpha={cfg.rec_loss_alpha}) "
        f"| steps={steps}, T={seq_len}, B={batch_size}, lr={lr} ---",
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
            logits, aux = model(x, return_aux=True)
            assert aux is not None
            ce_loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1))
            total_loss = ce_loss + cfg.rec_loss_alpha * aux["rec_loss"]
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if (step + 1) % eval_every == 0 or step == 0 or step == steps - 1:
            val_m = evaluate_photon_heldout(model, val_data, seq_len, batch_size=min(batch_size, 16), n_batches=12, device=device)
            elapsed = time.perf_counter() - t0
            if val_m["val_bpc"] < best_val_bpc:
                best_val_bpc = val_m["val_bpc"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            rec = {
                "step": step + 1,
                "train_ce": float(ce_loss.item()),
                "train_rec": float(aux["rec_loss"].item()),
                **val_m,
                "elapsed_s": elapsed,
            }
            history.append(rec)
            print(
                f"  [{name:18s}] step {step+1:4d}/{steps} | train_ce={ce_loss.item():.4f} | "
                f"BPC={val_m['val_bpc']:.4f} | rec_loss={val_m['val_rec_loss']:.4f} (cos={val_m['val_bottleneck_cos']:.3f}) | {elapsed:.1f}s",
                flush=True,
            )
            model.train()

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "name": name,
            "arch": "photon",
            "config": asdict(cfg),
            "state_dict": model.state_dict(),
            "best_state_dict": best_state if best_state is not None else model.state_dict(),
            "best_val_bpc": best_val_bpc,
            "n_params": n_params,
            "history": history,
            "final_metrics": history[-1],
        },
        ckpt_path,
    )
    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"  Saved {name} -> {ckpt_path} (best_val_bpc={best_val_bpc:.4f})", flush=True)
    return model, {
        "name": name,
        "n_params": n_params,
        "history": history,
        "best_val_bpc": best_val_bpc,
        "final": history[-1],
    }


def evaluate_meta_offset_bpc(
    photon_models: Dict[str, PhotonLM],
    val_data: torch.Tensor,
    device: torch.device,
    seq_len: int = 1024,
) -> Dict[str, Dict]:
    """Measure BPC by byte offset within a meta-context (0 .. C1*C2 - 1) on 32,768 held-out bytes."""
    print("\n" + "=" * 92, flush=True)
    print("[Suite 2] Within-Meta-Chunk Byte-Offset BPC Profile (Chunk-Boundary Bottleneck Diagnosis)", flush=True)
    print("=" * 92, flush=True)

    total_bytes = 32768
    n_seqs = total_bytes // seq_len
    xs = val_data[: n_seqs * seq_len].view(n_seqs, seq_len).to(device)
    ys = val_data[1 : n_seqs * seq_len + 1].view(n_seqs, seq_len).to(device)

    out = {}
    for mname, model in photon_models.items():
        model.eval()
        b_meta = model.cfg.meta_chunk_size
        c1 = model.cfg.c1
        with torch.no_grad():
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits, _ = model(xs)
            ce = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), ys.reshape(-1), reduction="none").view(n_seqs, seq_len)
        # Skip the first unconditioned meta-chunk (0..b_meta-1) so we inspect steady-state conditioned chunks!
        # Note: target token index k = pos + 1; offset within meta-chunk is k % b_meta!
        k_idx = torch.arange(1, seq_len + 1, device=device)
        steady_mask = k_idx >= b_meta
        offset_bpcs = []
        chunk_start_bpcs = []
        within_chunk_bpcs = []
        for off in range(b_meta):
            mask = steady_mask & ((k_idx % b_meta) == off)
            bpc_off = float(ce[:, mask].mean().item() / math.log(2.0))
            offset_bpcs.append(bpc_off)
            if off % c1 == 0:
                chunk_start_bpcs.append(bpc_off)
            else:
                within_chunk_bpcs.append(bpc_off)
        out[mname] = {
            "meta_chunk_size": b_meta,
            "c1": c1,
            "offset_bpc": offset_bpcs,
            "mean_chunk_boundary_bpc": sum(chunk_start_bpcs) / len(chunk_start_bpcs),
            "mean_within_chunk_ar_bpc": sum(within_chunk_bpcs) / max(1, len(within_chunk_bpcs)),
        }
        print(
            f"  {mname:22s} | chunk-boundary (j=0) BPC = {out[mname]['mean_chunk_boundary_bpc']:.4f} | "
            f"within-chunk local-AR (j>0) BPC = {out[mname]['mean_within_chunk_ar_bpc']:.4f} | "
            f"offsets={[round(v, 3) for v in offset_bpcs]}",
            flush=True,
        )
    return out


def evaluate_hiergen_vs_recgen_bpc(
    photon_models: Dict[str, PhotonLM],
    val_data: torch.Tensor,
    device: torch.device,
) -> List[Dict]:
    """Compare streaming HierGen vs RecGen continuation BPC after a 128-byte prompt up to T=1024 & 2048."""
    print("\n" + "=" * 92, flush=True)
    print("[Suite 3] Streaming HierGen vs RecGen Continuation BPC & Logit Agreement (T = 1024 & 2048)", flush=True)
    print("=" * 92, flush=True)

    rows = []
    prefill_len = 128
    for T_total in (1024, 2048):
        n_seqs = min(16, 32768 // T_total)
        # Need T_total + 1 tokens so every decoded meta-chunk has targets
        raw = val_data[: n_seqs * T_total + 1]
        xs = torch.stack([raw[i * T_total : (i + 1) * T_total] for i in range(n_seqs)]).to(device)
        # Note: after prefilling xs[:, :128], streaming meta-steps decode positions 128..T_total-1
        cont_len = T_total - prefill_len

        for mname, model in photon_models.items():
            m_bf16 = copy.deepcopy(model).to(device=device, dtype=torch.bfloat16).eval()
            b_meta = m_bf16.cfg.meta_chunk_size
            n_meta = cont_len // b_meta

            with torch.no_grad():
                c_hier = m_bf16.prefill_hiergen(xs[:, :prefill_len])
                c_rec = m_bf16.prefill_recgen(xs[:, :prefill_len])
                hier_logits_list = []
                rec_logits_list = []
                targets_list = []

                for s in range(n_meta):
                    target_meta = xs[:, prefill_len + s * b_meta : prefill_len + (s + 1) * b_meta]
                    _, l_h, c_hier = m_bf16.step_meta_hiergen(c_hier, teacher_tokens=target_meta, advance_global=True)
                    _, l_r, c_rec = m_bf16.step_meta_recgen(c_rec, teacher_tokens=target_meta, advance_global=True)
                    hier_logits_list.append(l_h.float())
                    rec_logits_list.append(l_r.float())
                    targets_list.append(target_meta)

                l_hier = torch.cat(hier_logits_list, dim=1)
                l_rec = torch.cat(rec_logits_list, dim=1)
                tgt = torch.cat(targets_list, dim=1)

                bpc_hier = float(F.cross_entropy(l_hier.reshape(-1, 256), tgt.reshape(-1)).item() / math.log(2.0))
                bpc_rec = float(F.cross_entropy(l_rec.reshape(-1, 256), tgt.reshape(-1)).item() / math.log(2.0))
                log_p_h = F.log_softmax(l_hier.reshape(-1, 256), dim=-1)
                log_p_r = F.log_softmax(l_rec.reshape(-1, 256), dim=-1)
                kld = float((log_p_h.exp() * (log_p_h - log_p_r)).sum(-1).clamp(min=0.0).mean().item())
                top1 = float((l_hier.argmax(-1) == l_rec.argmax(-1)).float().mean().item())

                # Also check free-running generation token agreement over 128 generated bytes
                gen_h, _ = m_bf16.generate_hiergen(xs[:4, :prefill_len], gen_len=128)
                gen_r, _ = m_bf16.generate_recgen(xs[:4, :prefill_len], gen_len=128)
                free_match_32 = float((gen_h[:, :32] == gen_r[:, :32]).float().mean().item())
                free_match_128 = float((gen_h == gen_r).float().mean().item())

                row = {
                    "context_length": T_total,
                    "model": mname,
                    "hiergen_bpc": bpc_hier,
                    "recgen_bpc": bpc_rec,
                    "recgen_bpc_delta": bpc_rec - bpc_hier,
                    "kld_rec_vs_hier": kld,
                    "top1_rec_vs_hier": top1,
                    "freerun_match_32B": free_match_32,
                    "freerun_match_128B": free_match_128,
                    "hiergen_global_kv_bytes_per_sample": c_hier.global_kv_nbytes() // n_seqs,
                    "recgen_global_kv_bytes_per_sample": c_rec.global_kv_nbytes() // n_seqs,
                }
                rows.append(row)
                print(
                    f"  [T={T_total:4d}] {mname:18s} | HierGen BPC={bpc_hier:.4f} | RecGen BPC={bpc_rec:.4f} "
                    f"(+{bpc_rec - bpc_hier:.4f}) | Top1={top1*100:5.1f}% | KLD={kld:.4f} | "
                    f"KV/sample: {row['hiergen_global_kv_bytes_per_sample']/1024:.1f}KB -> {row['recgen_global_kv_bytes_per_sample']/1024:.1f}KB",
                    flush=True,
                )
            del m_bf16
    return rows


def run_pf_de_tpm_benchmark(
    tf_model: RoPETransformerLM,
    ds_b0_model: DeltaStreamLM,
    ds_cotrain_model: DeltaStreamLM,
    p4x4_model: PhotonLM,
    p2x2_model: PhotonLM,
    val_data: torch.Tensor,
    device: torch.device,
    batch_size: int = 16,
) -> List[Dict]:
    """Fujitsu Table 1 / Table 2 Serving Benchmark: Prefill-Heavy (2048 in / 128 out)
    and Decode-Heavy (128 in / 2048 out) at Multi-Query Batch B=16!

    Reports per-sample State/KV Memory (GiB & KB), Throughput (K tok/s), and TPM = Throughput / State_GiB!
    (Also records total Peak GPU VRAM per sample so both state-TPM and total-VRAM-TPM are transparent.)
    """
    print("\n" + "=" * 92, flush=True)
    print(f"[Suite 4] Fujitsu PF (2048/128) & DE (128/2048) Multi-Query Serving Benchmark (B={batch_size})", flush=True)
    print("=" * 92, flush=True)

    regimes = [
        ("PF_2048in_128out", 2048, 128),
        ("DE_128in_2048out", 128, 2048),
    ]
    GIB = 1024.0 ** 3

    tf_bf16 = copy.deepcopy(tf_model).to(device=device, dtype=torch.bfloat16).eval()
    ds_bf16 = copy.deepcopy(ds_b0_model).to(device=device, dtype=torch.bfloat16).eval()
    co_bf16 = copy.deepcopy(ds_cotrain_model).to(device=device, dtype=torch.bfloat16).eval()
    p4_bf16 = copy.deepcopy(p4x4_model).to(device=device, dtype=torch.bfloat16).eval()
    p2_bf16 = copy.deepcopy(p2x2_model).to(device=device, dtype=torch.bfloat16).eval()

    rows = []
    for reg_name, in_len, out_len in regimes:
        print(f"\n  --- Regime: {reg_name} (B={batch_size}, generated tokens = {batch_size * out_len:,}) ---", flush=True)
        prompts = torch.stack([val_data[i * 256 : i * 256 + in_len] for i in range(batch_size)]).to(device)
        total_out_tokens = batch_size * out_len

        # 1. Vanilla RoPE Transformer
        gc.collect(); torch.cuda.empty_cache(); reset_cuda_peak()
        w_base = measure_cuda_vram()["allocated"]
        with torch.no_grad():
            # Warmup
            _, c_w = tf_bf16(prompts[:, :32], return_cache=True)
            _, _ = tf_bf16(prompts[:, 32:33], cache=c_w, return_cache=True)
            del c_w
            gc.collect(); torch.cuda.empty_cache(); reset_cuda_peak()
            cuda_sync(); t0 = time.perf_counter()
            logits, cache = tf_bf16(prompts, return_cache=True)
            nxt = logits[:, -1:, :].argmax(dim=-1)
            for _ in range(out_len - 1):
                logits, cache = tf_bf16(nxt, cache=cache, return_cache=True)
                nxt = logits[:, -1:, :].argmax(dim=-1)
            cuda_sync(); dt = time.perf_counter() - t0
            peak_dyn = max(1, measure_cuda_vram()["peak_allocated"] - w_base)
            kv_per_sample = cache.nbytes() / batch_size
            del cache
        rows.append(_make_tpm_row(reg_name, "T0_RoPE_Transformer", batch_size, total_out_tokens, dt, kv_per_sample, 0.0, peak_dyn / batch_size))

        # 2. Original DeltaStream (B0, strict O(1) GPU state)
        gc.collect(); torch.cuda.empty_cache(); reset_cuda_peak()
        w_base = measure_cuda_vram()["allocated"]
        with torch.no_grad():
            st_w = ds_bf16.init_state(batch_size, device=device, dtype=torch.bfloat16)
            _, st_w = ds_bf16(prompts[:, :32], state=st_w, return_state=True)
            del st_w
            gc.collect(); torch.cuda.empty_cache(); reset_cuda_peak()
            mgr_b0 = UncompressedManager()
            cuda_sync(); t0 = time.perf_counter()
            st = ds_bf16.init_state(batch_size, device=device, dtype=torch.bfloat16)
            logits, st = ds_bf16(prompts, state=st, return_state=True)
            nxt = logits[:, -1:, :].argmax(dim=-1)
            for _ in range(out_len - 1):
                logits, st = ds_bf16(nxt, state=st, return_state=True)
                nxt = logits[:, -1:, :].argmax(dim=-1)
            cuda_sync(); dt = time.perf_counter() - t0
            peak_dyn = max(1, measure_cuda_vram()["peak_allocated"] - w_base)
            for idx, (lt, ls) in enumerate(zip(st.layer_types, st.layers)):
                mgr_b0.compress_layer_state(idx, lt, ls, ls, step_idx=1)
            st_per_sample = mgr_b0.telemetry.persistent_total_bytes / batch_size
            del st
        rows.append(_make_tpm_row(reg_name, "B0_DeltaStream_3Tier", batch_size, total_out_tokens, dt, st_per_sample, 0.0, peak_dyn / batch_size))

        # 3. Co-Trained DeltaStream E5-INT8 + CPU System-RAM Archive (B=1 scaled or B=batch_size)
        gc.collect(); torch.cuda.empty_cache(); reset_cuda_peak()
        w_base = measure_cuda_vram()["allocated"]
        with torch.no_grad():
            mgr_co = CoTrainedSystemRAMArchiveManager(tier1_mode="int8")
            mgr_co.reset()
            cuda_sync(); t0 = time.perf_counter()
            st = co_bf16.init_state(batch_size, device=device, dtype=torch.bfloat16)
            logits, st = co_bf16(prompts, state=st, return_state=True, state_manager=mgr_co)
            nxt = logits[:, -1:, :].argmax(dim=-1)
            for _ in range(out_len - 1):
                logits, st = co_bf16(nxt, state=st, return_state=True, state_manager=mgr_co)
                nxt = logits[:, -1:, :].argmax(dim=-1)
            cuda_sync(); dt = time.perf_counter() - t0
            peak_dyn = max(1, measure_cuda_vram()["peak_allocated"] - w_base)
            gpu_st_per_sample = mgr_co.telemetry.persistent_total_bytes / batch_size
            ram_per_sample = mgr_co.telemetry.system_ram_bytes / batch_size
            del st
        rows.append(_make_tpm_row(reg_name, "DS_DecoupledCoTrain_E5_RAM", batch_size, total_out_tokens, dt, gpu_st_per_sample, ram_per_sample, peak_dyn / batch_size))

        # 4. PHOTON 4x4 HierGen & RecGen, and PHOTON 2x2 HierGen & RecGen
        for p_label, p_mod in [("PHOTON_4x4", p4_bf16), ("PHOTON_2x2", p2_bf16)]:
            # HierGen
            gc.collect(); torch.cuda.empty_cache(); reset_cuda_peak()
            w_base = measure_cuda_vram()["allocated"]
            with torch.no_grad():
                _, _ = p_mod.generate_hiergen(prompts[:, :32], gen_len=16)
                gc.collect(); torch.cuda.empty_cache(); reset_cuda_peak()
                cuda_sync(); t0 = time.perf_counter()
                _, c_h = p_mod.generate_hiergen(prompts, gen_len=out_len)
                cuda_sync(); dt = time.perf_counter() - t0
                peak_dyn = max(1, measure_cuda_vram()["peak_allocated"] - w_base)
                kv_h = c_h.nbytes() / batch_size
                del c_h
            rows.append(_make_tpm_row(reg_name, f"{p_label}_HierGen", batch_size, total_out_tokens, dt, kv_h, 0.0, peak_dyn / batch_size))

            # RecGen
            gc.collect(); torch.cuda.empty_cache(); reset_cuda_peak()
            w_base = measure_cuda_vram()["allocated"]
            with torch.no_grad():
                _, _ = p_mod.generate_recgen(prompts[:, :32], gen_len=16)
                gc.collect(); torch.cuda.empty_cache(); reset_cuda_peak()
                cuda_sync(); t0 = time.perf_counter()
                _, c_r = p_mod.generate_recgen(prompts, gen_len=out_len)
                cuda_sync(); dt = time.perf_counter() - t0
                peak_dyn = max(1, measure_cuda_vram()["peak_allocated"] - w_base)
                kv_r = c_r.nbytes() / batch_size
                del c_r
            rows.append(_make_tpm_row(reg_name, f"{p_label}_RecGen", batch_size, total_out_tokens, dt, kv_r, 0.0, peak_dyn / batch_size))

    return rows


def _make_tpm_row(
    regime: str,
    model_name: str,
    batch_size: int,
    total_out_tokens: int,
    elapsed_s: float,
    gpu_state_bytes_per_sample: float,
    sys_ram_bytes_per_sample: float,
    peak_dyn_vram_bytes_per_sample: float,
) -> Dict:
    GIB = 1024.0 ** 3
    k_tok_per_s = (total_out_tokens / max(elapsed_s, 1e-9)) / 1000.0
    state_gib = max(gpu_state_bytes_per_sample / GIB, 1e-12)
    dyn_vram_gib = max(peak_dyn_vram_bytes_per_sample / GIB, 1e-12)
    tpm_state = k_tok_per_s / state_gib
    tpm_dyn_vram = k_tok_per_s / dyn_vram_gib
    print(
        f"    {model_name:28s} | State/KV={gpu_state_bytes_per_sample/1024:7.1f}KB "
        f"(RAM={sys_ram_bytes_per_sample/1024:6.1f}KB) | Thru={k_tok_per_s:6.2f} K tok/s | "
        f"State-TPM={tpm_state:10.1f} K tok/s/GiB | DynVRAM-TPM={tpm_dyn_vram:8.1f}",
        flush=True,
    )
    return {
        "regime": regime,
        "model": model_name,
        "batch_size": batch_size,
        "gpu_state_kb_per_sample": gpu_state_bytes_per_sample / 1024.0,
        "sys_ram_kb_per_sample": sys_ram_bytes_per_sample / 1024.0,
        "peak_dyn_vram_kb_per_sample": peak_dyn_vram_bytes_per_sample / 1024.0,
        "throughput_k_tok_per_s": k_tok_per_s,
        "tpm_gpu_state_k_tok_s_gib": tpm_state,
        "tpm_dyn_vram_k_tok_s_gib": tpm_dyn_vram,
        "elapsed_s": elapsed_s,
    }


def main() -> None:
    device = get_device()
    train_data, val_data, corpus_name = ensure_real_text_corpus()
    print(f"=== PHOTON Controlled English LM Experiment on {device} ({corpus_name}) ===", flush=True)

    configs = {
        "PHOTON_4x4_a0": PhotonConfig(
            vocab_size=256, d_model=256, c1=4, c2=4, r1=2, r2=2,
            n_layers_enc1=1, n_layers_enc2=1, n_layers_dec2=1, n_layers_dec1=1,
            n_heads=4, d_ff=512, rec_loss_alpha=0.0,
        ),
        "PHOTON_4x4_a0p3": PhotonConfig(
            vocab_size=256, d_model=256, c1=4, c2=4, r1=2, r2=2,
            n_layers_enc1=1, n_layers_enc2=1, n_layers_dec2=1, n_layers_dec1=1,
            n_heads=4, d_ff=512, rec_loss_alpha=0.3,
        ),
        "PHOTON_2x2_a0": PhotonConfig(
            vocab_size=256, d_model=256, c1=2, c2=2, r1=2, r2=2,
            n_layers_enc1=1, n_layers_enc2=1, n_layers_dec2=1, n_layers_dec1=1,
            n_heads=4, d_ff=544, rec_loss_alpha=0.0,
        ),
        "PHOTON_2x2_a0p3": PhotonConfig(
            vocab_size=256, d_model=256, c1=2, c2=2, r1=2, r2=2,
            n_layers_enc1=1, n_layers_enc2=1, n_layers_dec2=1, n_layers_dec1=1,
            n_heads=4, d_ff=544, rec_loss_alpha=0.3,
        ),
    }

    t256_summaries = {}
    t512_summaries = {}
    t512_models: Dict[str, PhotonLM] = {}

    for base_name, p_cfg in configs.items():
        # Stage 1: 1,200 steps @ T=256
        m256, s256 = train_photon_lm(
            name=f"{base_name}_T256",
            model=PhotonLM(p_cfg),
            cfg=p_cfg,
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
        t256_summaries[base_name] = s256

        # Stage 2: 400 steps @ T=512 continuation
        m512_init = copy.deepcopy(m256)
        m512, s512 = train_photon_lm(
            name=f"{base_name}_T512",
            model=m512_init,
            cfg=p_cfg,
            train_data=train_data,
            val_data=val_data,
            device=device,
            steps=400,
            batch_size=16,
            seq_len=512,
            lr=5.0e-4,
            warmup=40,
            eval_every=100,
            seed=512,
        )
        t512_summaries[base_name] = s512
        t512_models[base_name] = m512

    # Load existing matched T=512 baselines for direct side-by-side comparison
    tf_ckpt = torch.load(CKPT_DIR / "T0_LM_T512.pt", map_location=device, weights_only=False)
    tf_m = RoPETransformerLM(ModelConfig(**tf_ckpt["config"])).to(device).eval()
    tf_m.load_state_dict(tf_ckpt.get("best_state_dict", tf_ckpt["state_dict"]))

    ds_ckpt = torch.load(CKPT_DIR / "B0_DS_LM_T512.pt", map_location=device, weights_only=False)
    ds_m = DeltaStreamLM(ModelConfig(**ds_ckpt["config"])).to(device).eval()
    ds_m.load_state_dict(ds_ckpt.get("best_state_dict", ds_ckpt["state_dict"]))

    co_ckpt = torch.load(CKPT_DIR / "DS_LM_DecoupledCoTrain_T512.pt", map_location=device, weights_only=False)
    co_m = DeltaStreamLM(ModelConfig(**co_ckpt["config"])).to(device).eval()
    co_m.load_state_dict(co_ckpt.get("best_state_dict", co_ckpt["state_dict"]))

    all_eval_models: Dict[str, nn.Module] = {
        "T0_RoPE_TF": tf_m,
        "B0_DS_3Tier": ds_m,
        "DS_DecoupledCoTrain": co_m,
        **t512_models,
    }
    multilen_res = evaluate_multilength_and_buckets(all_eval_models, val_data, device)
    offset_res = evaluate_meta_offset_bpc(t512_models, val_data, device, seq_len=1024)
    recgen_vs_hiergen_res = evaluate_hiergen_vs_recgen_bpc(t512_models, val_data, device)
    pf_de_tpm_res = run_pf_de_tpm_benchmark(
        tf_model=tf_m,
        ds_b0_model=ds_m,
        ds_cotrain_model=co_m,
        p4x4_model=t512_models["PHOTON_4x4_a0p3"],
        p2x2_model=t512_models["PHOTON_2x2_a0p3"],
        val_data=val_data,
        device=device,
        batch_size=16,
    )

    out_path = RESULTS_DIR / "photon_lm_results.json"
    out_path.write_text(
        json.dumps(
            {
                "corpus": corpus_name,
                "t256_training": t256_summaries,
                "t512_continuation": t512_summaries,
                "multilength_and_buckets": multilen_res,
                "within_meta_offset_bpc": offset_res,
                "hiergen_vs_recgen_streaming": recgen_vs_hiergen_res,
                "pf_de_serving_tpm_B16": pf_de_tpm_res,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved PHOTON English LM benchmark results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
