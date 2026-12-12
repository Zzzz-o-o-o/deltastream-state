"""Controlled MQAR Associative Recall & 128M Long-Context RTX 4060 Scaling Benchmarks for PHOTON.

Executes Steps 4 & 5 of the PHOTON reference evaluation:
  Part A (MQAR Associative Recall & Capacity Saturation, ~700k matched params):
    - Trains PHOTON_MQAR_4x4 (~698k) and PHOTON_MQAR_2x2 (~697k) on the identical leak-free
      MQAR curriculum (1,800 steps, B=64, seed=42) used for T0_MQAR (698.5k) and DS_MQAR_3tier (705.0k).
    - Evaluates across all 9 saturation & long-distractor conditions (kv=16..128, dist=32..512),
      plus dissects accuracy by structural query position within PHOTON's hierarchy
      (meta-chunk boundary vs within-chunk local-AR vs interior chunk boundary).
  Part B (128M-Scale 16L [4+4+4+4, d=768, H=12] Long-Context Scaling on RTX 4060 8GB, T=1k..128k):
    - Measures Global+Local KV/State MB, GPU-Resident Active Weights MB, Peak VRAM MB,
      Decode Latency (ms/tok), Throughput (tok/s), and State-TPM (K tok/s/GiB) across
      T = 1,024, 4,096, 8,192, 32,768, 131,072 for PHOTON_4x4 (HierGen & RecGen) and
      PHOTON_2x2 (HierGen & RecGen), directly comparable to Phase 4D (TF_MHA, TF_GQA, DeltaStream).
"""

from __future__ import annotations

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
    count_parameters,
    cuda_sync,
    get_device,
    measure_cuda_vram,
    model_weight_bytes,
    reset_cuda_peak,
    set_seed,
)
from src.datasets import MQARGenerator
from src.photon import PhotonConfig, PhotonHierCache, PhotonLM, PhotonRecCache
from src.transformer import KVCacheLayer, TransformerKVCache

RESULTS_DIR = ROOT / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints"


def cosine_lr(step: int, total_steps: int, warmup: int, max_lr: float, min_lr: float) -> float:
    if step < warmup:
        return max_lr * (step + 1) / max(1, warmup)
    prog = (step - warmup) / max(1, total_steps - warmup)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def eval_photon_mqar_quick(model: PhotonLM, mqar: MQARGenerator, num_kv: int, d_len: int, device: torch.device) -> float:
    model.eval()
    gen = torch.Generator().manual_seed(8888 + num_kv * 17 + d_len)
    corr, tot = 0, 0
    with torch.no_grad():
        for _ in range(8):
            x, y, qm = mqar.sample_batch(32, num_kv, num_queries=min(num_kv, 32), distractor_len=d_len, device=device, generator=gen)
            l, _ = model(x)
            corr += int((l.argmax(-1)[qm] == y[qm]).sum().item())
            tot += int(qm.sum().item())
    return corr / max(1, tot)


def train_photon_mqar(
    name: str,
    cfg: PhotonConfig,
    mqar: MQARGenerator,
    device: torch.device,
    steps: int = 1800,
    lr: float = 1.5e-3,
    batch_size: int = 64,
    warmup: int = 100,
    seed: int = 42,
) -> Tuple[PhotonLM, Dict]:
    ckpt_path = CKPT_DIR / f"{name}.pt"
    model = PhotonLM(cfg).to(device)
    if ckpt_path.exists():
        c = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(c["state_dict"])
        print(f"\n--- Loaded cached {name} ({c['n_params']/1e3:.1f}k params) | final={c['final_metrics']} ---", flush=True)
        return model, {"name": name, "n_params": c["n_params"], "history": c["history"], "final": c["final_metrics"]}

    set_seed(seed)
    model = PhotonLM(cfg).to(device)
    n_params = count_parameters(model)
    print(
        f"\n--- Training {name} ({n_params/1e3:.1f}k params, {cfg.c1}x{cfg.c2}, alpha={cfg.rec_loss_alpha}) "
        f"| steps={steps}, lr={lr} ---",
        flush=True,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    gen = torch.Generator().manual_seed(seed)
    history = []
    t0 = time.perf_counter()

    model.train()
    for step in range(steps):
        cur_lr = cosine_lr(step, steps, warmup, lr, lr * 0.08)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        # Identical progressive kv curriculum to scripts/train_mqar_fair.py
        if step < 300:
            n_kv, d_len = 4, 8
        elif step < 700:
            n_kv, d_len = 8, 16
        elif step < 1200:
            n_kv, d_len = 16, [16, 32][step % 2]
        else:
            n_kv = [16, 24, 32][step % 3]
            d_len = [16, 32, 64][step % 3]

        x, y, _ = mqar.sample_batch(
            batch_size=batch_size,
            num_kv=n_kv,
            num_queries=min(n_kv, 32),
            distractor_len=d_len,
            device=device,
            generator=gen,
        )
        opt.zero_grad(set_to_none=True)
        logits, aux = model(x, return_aux=True)
        assert aux is not None
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-100)
        loss = ce + cfg.rec_loss_alpha * aux["rec_loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if (step + 1) % 300 == 0 or step == steps - 1:
            a16 = eval_photon_mqar_quick(model, mqar, 16, 32, device)
            a32 = eval_photon_mqar_quick(model, mqar, 32, 32, device)
            a64 = eval_photon_mqar_quick(model, mqar, 64, 32, device)
            elapsed = time.perf_counter() - t0
            rec = {
                "step": step + 1,
                "train_ce": float(ce.item()),
                "train_rec": float(aux["rec_loss"].item()),
                "acc_kv16": a16,
                "acc_kv32": a32,
                "acc_kv64_zs": a64,
                "elapsed_s": elapsed,
            }
            history.append(rec)
            print(
                f"  [{name:16s}] step {step+1:4d}/{steps} | ce={ce.item():.4f} | rec={aux['rec_loss'].item():.3f} | "
                f"kv16={a16*100:5.1f}% | kv32={a32*100:5.1f}% | kv64(ZS)={a64*100:5.1f}% | {elapsed:.1f}s",
                flush=True,
            )
            model.train()

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "name": name,
            "arch": "photon",
            "config": asdict(cfg),
            "mqar_meta": {"n_keys": mqar.n_keys, "n_vals": mqar.n_vals, "n_distractors": mqar.n_distractors},
            "state_dict": model.state_dict(),
            "n_params": n_params,
            "history": history,
            "final_metrics": history[-1],
        },
        ckpt_path,
    )
    print(f"  Saved -> {ckpt_path}", flush=True)
    return model, {"name": name, "n_params": n_params, "history": history, "final": history[-1]}


def eval_photon_mqar_detailed(
    model: PhotonLM,
    batches: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    mode: str = "hiergen",
) -> Dict:
    """Evaluate PHOTON on MQAR batches (either teacher-forced HierGen or RecGen after KV+distractor prefill),
    plus break down accuracy by structural query position within PHOTON's hierarchy!
    """
    c1, c2 = model.cfg.c1, model.cfg.c2
    b_meta = c1 * c2
    elem_bytes = 2  # BF16 KV accounting matching Phase 4A baselines

    corr = 0
    tot = 0
    zone_corr = {"meta_boundary": 0, "within_chunk": 0, "interior_chunk_boundary": 0}
    zone_tot = {"meta_boundary": 0, "within_chunk": 0, "interior_chunk_boundary": 0}
    total_time = 0.0
    total_tokens = 0
    last_kv_bytes = 0

    with torch.no_grad():
        for x, y, q_mask in batches:
            B, T = x.shape
            cuda_sync()
            t0 = time.perf_counter()

            if mode == "hiergen":
                logits, _ = model(x)
                # Analytic HierGen global KV cache bytes at sequence length T (BF16)
                m1 = T // c1
                m2 = T // b_meta
                kv_enc1 = B * model.cfg.n_layers_enc1 * 2 * m1 * model.cfg.d_model * elem_bytes
                kv_enc2 = B * model.cfg.n_layers_enc2 * 2 * m2 * model.cfg.d_model * elem_bytes
                kv_local = B * c2 * model.cfg.n_layers_dec1 * 2 * (model.cfg.r1 + c1) * model.cfg.d_model * elem_bytes
                last_kv_bytes = kv_enc1 + kv_enc2 + kv_local
            else:
                # RecGen: prefill complete meta-chunks up to start of query region, then step_meta_recgen!
                first_q = int(q_mask[0].nonzero(as_tuple=False)[0].item())
                prefill_meta = max(1, first_q // b_meta)
                p_len = prefill_meta * b_meta
                # Pad x to full meta-chunk multiple for streaming step_meta_recgen
                rem = (T + 1 - p_len)
                n_steps = math.ceil(rem / b_meta)
                need_len = p_len + n_steps * b_meta
                if need_len > T:
                    pad = torch.zeros((B, need_len - T), dtype=x.dtype, device=x.device)
                    x_pad = torch.cat([x, pad], dim=1)
                else:
                    x_pad = x
                c_rec = model.prefill_recgen(x_pad[:, :p_len])
                # Prefix logits (before p_len - 1) aren't queried (first_q >= p_len), fill zeros
                prefix_logits = torch.zeros((B, p_len - 1, model.cfg.vocab_size), device=x.device, dtype=torch.float32)
                s_logits = [prefix_logits]
                for s in range(n_steps):
                    t_meta = x_pad[:, p_len + s * b_meta : p_len + (s + 1) * b_meta]
                    _, l_m, c_rec = model.step_meta_recgen(c_rec, teacher_tokens=t_meta, advance_global=(s < n_steps - 1))
                    s_logits.append(l_m.float())
                logits = torch.cat(s_logits, dim=1)[:, :T, :]
                last_kv_bytes = c_rec.nbytes()

            cuda_sync()
            total_time += time.perf_counter() - t0
            total_tokens += B * T

            preds = logits.argmax(dim=-1)
            corr += int((preds[q_mask] == y[q_mask]).sum().item())
            tot += int(q_mask.sum().item())

            # Structural zone breakdown across positions pos where q_mask[:, pos] is True
            # Remember: logits[:, pos] corresponds to target index k = pos + 1!
            pos_idx = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
            k_q = pos_idx[q_mask] + 1
            hit_q = (preds[q_mask] == y[q_mask])

            m_meta = (k_q % b_meta) == 0
            m_within = (k_q % c1) != 0
            m_interior = (~m_meta) & (~m_within)

            zone_corr["meta_boundary"] += int(hit_q[m_meta].sum().item())
            zone_tot["meta_boundary"] += int(m_meta.sum().item())
            zone_corr["within_chunk"] += int(hit_q[m_within].sum().item())
            zone_tot["within_chunk"] += int(m_within.sum().item())
            zone_corr["interior_chunk_boundary"] += int(hit_q[m_interior].sum().item())
            zone_tot["interior_chunk_boundary"] += int(m_interior.sum().item())

    return {
        "accuracy": corr / max(1, tot),
        "acc_meta_boundary": zone_corr["meta_boundary"] / max(1, zone_tot["meta_boundary"]),
        "acc_within_chunk": zone_corr["within_chunk"] / max(1, zone_tot["within_chunk"]),
        "acc_interior_chunk_boundary": zone_corr["interior_chunk_boundary"] / max(1, zone_tot["interior_chunk_boundary"]),
        "state_bytes_gpu": last_kv_bytes,
        "system_ram_bytes": 0,
        "tokens_per_s": total_tokens / max(total_time, 1e-9),
    }


def run_part_a_mqar(device: torch.device) -> Dict:
    print("\n" + "=" * 92, flush=True)
    print("[Part A] PHOTON MQAR Associative Recall & Saturation Benchmark (~700k Matched Params)", flush=True)
    print("=" * 92, flush=True)

    mqar = MQARGenerator(n_keys=128, n_vals=64, n_distractors=32)

    cfg_4x4 = PhotonConfig(
        vocab_size=mqar.vocab_size, d_model=128, c1=4, c2=4, r1=2, r2=2,
        n_layers_enc1=1, n_layers_enc2=1, n_layers_dec2=1, n_layers_dec1=1,
        n_heads=4, d_ff=152, attn_qk_bias=True, use_post_norm=False, rec_loss_alpha=0.3,
    )
    cfg_2x2 = PhotonConfig(
        vocab_size=mqar.vocab_size, d_model=128, c1=2, c2=2, r1=2, r2=2,
        n_layers_enc1=1, n_layers_enc2=1, n_layers_dec2=1, n_layers_dec1=1,
        n_heads=4, d_ff=168, attn_qk_bias=True, use_post_norm=False, rec_loss_alpha=0.3,
    )

    m4, sum4 = train_photon_mqar("PHOTON_MQAR_4x4", cfg_4x4, mqar, device, steps=1800, lr=1.5e-3)
    m2, sum2 = train_photon_mqar("PHOTON_MQAR_2x2", cfg_2x2, mqar, device, steps=1800, lr=1.5e-3)

    m4_bf16 = m4.to(device=device, dtype=torch.bfloat16).eval()
    m2_bf16 = m2.to(device=device, dtype=torch.bfloat16).eval()

    conditions = [
        ("kv16_d32", 16, 32, False),
        ("kv32_d32", 32, 32, False),
        ("kv48_d64", 48, 64, False),
        ("kv64_d64", 64, 64, True),
        ("kv96_d64", 96, 64, True),
        ("kv128_d64", 128, 64, True),
        ("kv32_d256", 32, 256, False),
        ("kv64_d512", 64, 512, True),
        ("kv128_d512", 128, 512, True),
    ]

    eval_rows = []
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
        print(f"\n  Condition: {cname} (kv={num_kv}, dist={dist_len}, T={T}, early_only={early_only})", flush=True)

        for label, mod, mode in [
            ("PHOTON_4x4_HierGen", m4_bf16, "hiergen"),
            ("PHOTON_4x4_RecGen", m4_bf16, "recgen"),
            ("PHOTON_2x2_HierGen", m2_bf16, "hiergen"),
            ("PHOTON_2x2_RecGen", m2_bf16, "recgen"),
        ]:
            r = eval_photon_mqar_detailed(mod, batches, mode=mode)
            rec = {
                "condition": cname,
                "num_kv": num_kv,
                "distractor_len": dist_len,
                "seq_len": T,
                "early_only": early_only,
                "method": label,
                **r,
            }
            eval_rows.append(rec)
            print(
                f"    {label:20s} | Acc={r['accuracy']*100:5.1f}% "
                f"[meta={r['acc_meta_boundary']*100:5.1f}%, within={r['acc_within_chunk']*100:5.1f}%, int_bnd={r['acc_interior_chunk_boundary']*100:4.1f}%] "
                f"| KV={r['state_bytes_gpu']/1024:5.1f}KB (B=8)",
                flush=True,
            )

    return {
        "training": {"PHOTON_MQAR_4x4": sum4, "PHOTON_MQAR_2x2": sum2},
        "saturation_eval": eval_rows,
    }


def run_part_b_128m_longctx_scaling(device: torch.device) -> List[Dict]:
    """Benchmark 128M-scale (16L = 4+4+4+4, d=768, H=12) PHOTON HierGen & RecGen on RTX 4060 8GB
    across T = 1k, 4k, 8k, 32k, 128k, directly comparable to Phase 4D (TF_MHA, TF_GQA, DeltaStream).
    """
    print("\n" + "=" * 92, flush=True)
    print("[Part B] 128M-Scale (16L: 4+4+4+4, d=768, H=12) RTX 4060 8GB Long-Context Scaling (1k -> 128k)", flush=True)
    print("=" * 92, flush=True)

    ctx_lengths = [1024, 4096, 8192, 32768, 131072]
    GIB = 1024.0 ** 3

    photon_specs = [
        (
            "PHOTON_4x4",
            PhotonConfig(
                vocab_size=32000, d_model=768, c1=4, c2=4, r1=2, r2=2,
                n_layers_enc1=4, n_layers_enc2=4, n_layers_dec2=4, n_layers_dec1=4,
                n_heads=12, d_ff=2304, tie_dec_weights=True,
            ),
        ),
        (
            "PHOTON_2x2",
            PhotonConfig(
                vocab_size=32000, d_model=768, c1=2, c2=2, r1=2, r2=2,
                n_layers_enc1=4, n_layers_enc2=4, n_layers_dec2=4, n_layers_dec1=4,
                n_heads=12, d_ff=2432, tie_dec_weights=True,
            ),
        ),
    ]

    rows = []
    for base_label, cfg in photon_specs:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        model = PhotonLM(cfg).to(device=device, dtype=torch.bfloat16).eval()
        n_params = count_parameters(model)
        w_full = model_weight_bytes(model)
        w_rec = model.active_recgen_decode_weight_bytes()
        head_dim = cfg.d_model // cfg.n_heads
        b_meta = cfg.meta_chunk_size
        print(
            f"\n  --- {base_label} 128M_16L ({n_params/1e6:.1f}M params | Full Weights={w_full/1e6:.1f}MB | "
            f"RecGen Active Weights={w_rec/1e6:.1f}MB) ---",
            flush=True,
        )

        for mode in ("HierGen", "RecGen"):
            variant = f"{base_label}_{mode}"
            if mode == "RecGen" and device.type == "cuda":
                model.enc_tok_emb.to("cpu")
                if model.chunker1_proj is not None:
                    model.chunker1_proj.to("cpu")
                model.enc1.to("cpu")
                torch.cuda.empty_cache()

            try:
                for T in ctx_lengths:
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                        reset_cuda_peak()

                    m1_past = (T // cfg.c1) - cfg.c2
                    m2_past = (T // b_meta) - 1
                    try:
                        kv2_layers = [
                            KVCacheLayer(
                                k=torch.zeros(1, cfg.n_heads, m2_past, head_dim, device=device, dtype=torch.bfloat16),
                                v=torch.zeros(1, cfg.n_heads, m2_past, head_dim, device=device, dtype=torch.bfloat16),
                            )
                            for _ in range(cfg.n_layers_enc2)
                        ]
                        kv_enc2 = TransformerKVCache(layers=kv2_layers, seq_len=m2_past)
                        last_x2 = torch.zeros(1, cfg.d_model, device=device, dtype=torch.bfloat16)

                        if mode == "HierGen":
                            kv1_layers = [
                                KVCacheLayer(
                                    k=torch.zeros(1, cfg.n_heads, m1_past, head_dim, device=device, dtype=torch.bfloat16),
                                    v=torch.zeros(1, cfg.n_heads, m1_past, head_dim, device=device, dtype=torch.bfloat16),
                                )
                                for _ in range(cfg.n_layers_enc1)
                            ]
                            kv_enc1 = TransformerKVCache(layers=kv1_layers, seq_len=m1_past)
                            base_cache_h = PhotonHierCache(kv_enc1=kv_enc1, kv_enc2=kv_enc2, last_x2=last_x2, meta_steps=m2_past)

                            with torch.no_grad():
                                # Warmup 1 meta-step (generating b_meta tokens) without mutating pre-allocated cache
                                _, _, c_out = model.step_meta_hiergen(base_cache_h, advance_global=True)
                                kv_bytes = c_out.nbytes()
                                del c_out
                                cuda_sync()
                                reset_cuda_peak()
                                iters = 8 if T >= 32768 else 16
                                t0 = time.perf_counter()
                                for _ in range(iters):
                                    _, _, c_tmp = model.step_meta_hiergen(base_cache_h, advance_global=True)
                                    del c_tmp
                                cuda_sync()
                                dt_per_meta = (time.perf_counter() - t0) / iters
                                peak = measure_cuda_vram()["peak_allocated"]
                            del base_cache_h, kv_enc1, kv1_layers
                        else:
                            base_cache_r = PhotonRecCache(kv_enc2=kv_enc2, last_x2=last_x2, meta_steps=m2_past)
                            with torch.no_grad():
                                _, _, c_out = model.step_meta_recgen(base_cache_r, advance_global=True)
                                kv_bytes = c_out.nbytes()
                                del c_out
                                cuda_sync()
                                reset_cuda_peak()
                                iters = 8 if T >= 32768 else 16
                                t0 = time.perf_counter()
                                for _ in range(iters):
                                    _, _, c_tmp = model.step_meta_recgen(base_cache_r, advance_global=True)
                                    del c_tmp
                                cuda_sync()
                                dt_per_meta = (time.perf_counter() - t0) / iters
                                peak = measure_cuda_vram()["peak_allocated"]
                            del base_cache_r

                        dt_per_tok = dt_per_meta / b_meta
                        tps = 1.0 / max(dt_per_tok, 1e-9)
                        tpm = (tps / 1000.0) / max(kv_bytes / GIB, 1e-12)
                        w_active = w_full if mode == "HierGen" else w_rec

                        rows.append(
                            {
                                "scale": "128M_16L",
                                "model": variant,
                                "context_length": T,
                                "oom": False,
                                "weights_mb": w_active / 1e6,
                                "full_weights_mb": w_full / 1e6,
                                "state_or_kv_mb": kv_bytes / 1e6,
                                "peak_vram_mb": peak / 1e6,
                                "decode_ms_per_tok": dt_per_tok * 1000.0,
                                "decode_tps": tps,
                                "state_tpm_k_tok_s_gib": tpm,
                            }
                        )
                        print(
                            f"    {variant:20s} @T={T:6d} | KV={kv_bytes/1e6:6.2f}MB | ActiveW={w_active/1e6:5.1f}MB | "
                            f"PeakVRAM={peak/1e6:6.1f}MB | Decode={dt_per_tok*1000:5.2f} ms/tok ({tps:6.0f} tok/s) | "
                            f"TPM={tpm:8.1f} K/s/GiB",
                            flush=True,
                        )
                        del kv_enc2, kv2_layers, last_x2
                    except torch.cuda.OutOfMemoryError:
                        rows.append(
                            {
                                "scale": "128M_16L",
                                "model": variant,
                                "context_length": T,
                                "oom": True,
                                "weights_mb": (w_full if mode == "HierGen" else w_rec) / 1e6,
                                "full_weights_mb": w_full / 1e6,
                                "state_or_kv_mb": float("nan"),
                                "peak_vram_mb": float("nan"),
                                "decode_ms_per_tok": float("nan"),
                                "decode_tps": 0.0,
                                "state_tpm_k_tok_s_gib": 0.0,
                            }
                        )
                        print(f"    {variant:20s} @T={T:6d} | OOM on RTX 4060 8GB!", flush=True)
                        gc.collect()
                        torch.cuda.empty_cache()
            finally:
                if mode == "RecGen" and device.type == "cuda":
                    model.enc_tok_emb.to(device)
                    if model.chunker1_proj is not None:
                        model.chunker1_proj.to(device)
                    model.enc1.to(device)

        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return rows


def main() -> None:
    device = get_device()
    set_seed(42)
    mqar_res = run_part_a_mqar(device)
    scaling_res = run_part_b_128m_longctx_scaling(device)

    out_path = RESULTS_DIR / "photon_mqar_and_scaling_results.json"
    out_path.write_text(
        json.dumps(
            {
                "mqar_benchmark": mqar_res,
                "gpu_scaling_128m_1k_to_128k": scaling_res,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved PHOTON MQAR & 128M Long-Context Scaling results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
