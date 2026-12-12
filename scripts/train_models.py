"""Train matched RoPE Transformer and DeltaStream checkpoints for controlled experiments.

Suite 1: Real English Text Byte-Level Language Model (V=256, T=256)
  - T0_LM        : 4L RoPE Transformer (d=256, H=4)
  - DS_LM_3tier  : 4L DeltaStream (DF, SC, DF, AV; d=256, H=4, d_k=32, d_v=64, N_s=64)
  - DS_LM_pureDF : 4L Pure DeltaFlow (4x DF; d=256, H=4, d_k=32, d_v=64)

Suite 2: Associative Recall & Saturation Benchmark (MQAR)
  - T0_MQAR        : 4L RoPE Transformer (d=192, H=4)
  - DS_MQAR_3tier  : 4L DeltaStream (DF, SC, DF, AV; d=192, H=4, d_k=24, d_v=48, N_s=32)
  - DS_MQAR_pureDF : 4L Pure DeltaFlow (4x DF; d=192, H=4, d_k=24, d_v=48)
"""

from __future__ import annotations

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

from src.common import ModelConfig, count_parameters, get_device, set_seed
from src.datasets import MQARGenerator, ensure_real_text_corpus, sample_lm_batch
from src.deltastream import DeltaStreamLM
from src.transformer import RoPETransformerLM

CKPT_DIR = ROOT / "results" / "checkpoints"


def cosine_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def evaluate_lm(
    model: nn.Module,
    val_data: torch.Tensor,
    seq_len: int,
    batch_size: int,
    n_batches: int,
    device: torch.device,
) -> Dict[str, float]:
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


def train_lm_model(
    name: str,
    model: nn.Module,
    cfg: ModelConfig,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    device: torch.device,
    steps: int = 1200,
    batch_size: int = 24,
    seq_len: int = 256,
    lr: float = 2e-3,
    warmup: int = 100,
    seed: int = 42,
) -> Dict:
    ckpt_path = CKPT_DIR / f"{name}.pt"
    if ckpt_path.exists():
        c = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        print(f"\n--- Skipping already trained {name} ({c['n_params']/1e6:.3f}M params) | final={c['final_metrics']} ---", flush=True)
        return {"name": name, "n_params": c["n_params"], "history": c["history"], "final": c["final_metrics"]}

    set_seed(seed)
    model = model.to(device)
    n_params = count_parameters(model)
    print(f"\n--- Training {name} ({n_params/1e6:.3f}M params) | steps={steps}, T={seq_len}, B={batch_size}, lr={lr} ---", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    gen = torch.Generator().manual_seed(seed)
    history = []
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

        if (step + 1) % 200 == 0 or step == 0 or step == steps - 1:
            val_m = evaluate_lm(model, val_data, seq_len, batch_size=16, n_batches=12, device=device)
            elapsed = time.perf_counter() - t0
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
                f"val_loss={val_m['val_loss']:.4f} | BPC={val_m['val_bpc']:.4f} | "
                f"PPL={val_m['val_ppl']:.2f} | {elapsed:.1f}s"
            )
            model.train()

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / f"{name}.pt"
    torch.save(
        {
            "name": name,
            "arch": "transformer" if isinstance(model, RoPETransformerLM) else "deltastream",
            "config": asdict(cfg),
            "state_dict": model.state_dict(),
            "n_params": n_params,
            "history": history,
            "final_metrics": history[-1],
        },
        ckpt_path,
    )
    print(f"  Saved checkpoint -> {ckpt_path}")
    return {"name": name, "n_params": n_params, "history": history, "final": history[-1]}


def evaluate_mqar(
    model: nn.Module,
    mqar: MQARGenerator,
    num_kv: int,
    distractor_len: int,
    device: torch.device,
    n_batches: int = 12,
    batch_size: int = 32,
    query_early_only: bool = False,
) -> float:
    model.eval()
    gen = torch.Generator().manual_seed(7777 + num_kv * 13 + distractor_len)
    correct = 0
    total = 0
    with torch.no_grad():
        for _ in range(n_batches):
            x, y, q_mask = mqar.sample_batch(
                batch_size=batch_size,
                num_kv=num_kv,
                num_queries=min(num_kv, 32),
                distractor_len=distractor_len,
                device=device,
                generator=gen,
                query_early_only=query_early_only,
            )
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits, _ = model(x)
            preds = logits.argmax(dim=-1)
            correct += int((preds[q_mask] == y[q_mask]).sum().item())
            total += int(q_mask.sum().item())
    return correct / max(1, total)


def train_mqar_model(
    name: str,
    model: nn.Module,
    cfg: ModelConfig,
    mqar: MQARGenerator,
    device: torch.device,
    steps: int = 2000,
    batch_size: int = 48,
    lr: float = 2e-3,
    warmup: int = 150,
    seed: int = 42,
) -> Dict:
    """Train on mixed-load MQAR (num_kv in [12..32], distractor_len in [16..64]) so
    both Transformer and DeltaStream (DF+SC+AV) learn clean associative recall and
    can be fairly stress-tested on saturated loads (kv=48, 64, 96, 128, 192)!
    """
    ckpt_path = CKPT_DIR / f"{name}.pt"
    if ckpt_path.exists():
        c = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        print(f"\n--- Skipping already trained {name} ({c['n_params']/1e6:.3f}M params) | final={c['final_metrics']} ---", flush=True)
        return {"name": name, "n_params": c["n_params"], "history": c["history"], "final": c["final_metrics"]}

    set_seed(seed)
    model = model.to(device)
    n_params = count_parameters(model)
    print(f"\n--- Training {name} ({n_params/1e6:.3f}M params) | MQAR steps={steps}, B={batch_size}, lr={lr} ---", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    gen = torch.Generator().manual_seed(seed)
    history = []
    t0 = time.perf_counter()

    kv_choices = [12, 16, 24, 32]
    dist_choices = [16, 32, 64, 128]

    model.train()
    for step in range(steps):
        cur_lr = cosine_lr(step, steps, warmup, lr, lr * 0.05)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        # Curriculum: first 400 steps favor kv=12..24, then full 12..32
        if step < 400:
            n_kv = kv_choices[step % 3]
            d_len = dist_choices[step % 2]
        else:
            n_kv = kv_choices[step % len(kv_choices)]
            d_len = dist_choices[(step // 4) % len(dist_choices)]

        x, y, _ = mqar.sample_batch(
            batch_size=batch_size,
            num_kv=n_kv,
            num_queries=min(n_kv, 24),
            distractor_len=d_len,
            device=device,
            generator=gen,
        )
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits, _ = model(x)
            loss = F.cross_entropy(logits.float().view(-1, logits.shape[-1]), y.view(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if (step + 1) % 400 == 0 or step == steps - 1:
            acc16 = evaluate_mqar(model, mqar, num_kv=16, distractor_len=32, device=device, n_batches=6)
            acc32 = evaluate_mqar(model, mqar, num_kv=32, distractor_len=32, device=device, n_batches=6)
            acc64 = evaluate_mqar(model, mqar, num_kv=64, distractor_len=32, device=device, n_batches=6)
            elapsed = time.perf_counter() - t0
            rec = {
                "step": step + 1,
                "train_loss": float(loss.item()),
                "acc_kv16": acc16,
                "acc_kv32": acc32,
                "acc_kv64_zs": acc64,
                "elapsed_s": elapsed,
            }
            history.append(rec)
            print(
                f"  [{name}] step {step+1:4d}/{steps} | loss={loss.item():.4f} | "
                f"kv16={acc16*100:5.1f}% | kv32={acc32*100:5.1f}% | kv64(ZS)={acc64*100:5.1f}% | {elapsed:.1f}s"
            )
            model.train()

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / f"{name}.pt"
    torch.save(
        {
            "name": name,
            "arch": "transformer" if isinstance(model, RoPETransformerLM) else "deltastream",
            "config": asdict(cfg),
            "mqar_meta": {
                "n_keys": mqar.n_keys,
                "n_vals": mqar.n_vals,
                "n_distractors": mqar.n_distractors,
            },
            "state_dict": model.state_dict(),
            "n_params": n_params,
            "history": history,
            "final_metrics": history[-1],
        },
        ckpt_path,
    )
    print(f"  Saved checkpoint -> {ckpt_path}")
    return {"name": name, "n_params": n_params, "history": history, "final": history[-1]}


def main() -> None:
    device = get_device()
    print(f"Training matched models on device: {device}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    # ------------------------------------------------------------------
    # Suite 1: Real English Text Byte-Level LM
    # ------------------------------------------------------------------
    train_data, val_data, source_name = ensure_real_text_corpus()
    print(
        f"\n[Suite 1] Real English Byte-LM Corpus: {source_name} | "
        f"train={len(train_data)/1e6:.2f}M bytes, val={len(val_data)/1e6:.2f}M bytes"
    )

    lm_summaries = {}

    cfg_tf_lm = ModelConfig(
        vocab_size=256, d_model=256, n_layers=4, n_heads=4, d_ff=704, max_seq_len=32768
    )
    lm_summaries["T0_LM"] = train_lm_model(
        "T0_LM", RoPETransformerLM(cfg_tf_lm), cfg_tf_lm, train_data, val_data,
        device=device, steps=1200, batch_size=24, seq_len=256, lr=1.5e-3, warmup=100, seed=42
    )

    cfg_ds_lm = ModelConfig(
        vocab_size=256, d_model=256, n_layers=4, n_heads=4, d_k=32, d_v=64, d_ff=704,
        layer_types=["DF", "SC", "DF", "AV"], wy_chunk_size=32, ttt_chunk_size=16, n_slots=64,
    )
    lm_summaries["DS_LM_3tier"] = train_lm_model(
        "DS_LM_3tier", DeltaStreamLM(cfg_ds_lm), cfg_ds_lm, train_data, val_data,
        device=device, steps=1200, batch_size=24, seq_len=256, lr=2.0e-3, warmup=100, seed=42
    )

    cfg_df_lm = ModelConfig(
        vocab_size=256, d_model=256, n_layers=4, n_heads=4, d_k=32, d_v=64, d_ff=704,
        layer_types=["DF", "DF", "DF", "DF"], wy_chunk_size=32,
    )
    lm_summaries["DS_LM_pureDF"] = train_lm_model(
        "DS_LM_pureDF", DeltaStreamLM(cfg_df_lm), cfg_df_lm, train_data, val_data,
        device=device, steps=1200, batch_size=24, seq_len=256, lr=2.0e-3, warmup=100, seed=42
    )

    # ------------------------------------------------------------------
    # Suite 2: Associative Recall & Capacity-Saturation MQAR
    # ------------------------------------------------------------------
    mqar = MQARGenerator(n_keys=256, n_vals=256, n_distractors=64)
    print(f"\n[Suite 2] MQAR Benchmark | vocab_size={mqar.vocab_size}")

    mqar_summaries = {}

    cfg_tf_mqar = ModelConfig(
        vocab_size=mqar.vocab_size, d_model=192, n_layers=4, n_heads=4, d_ff=512, max_seq_len=32768
    )
    mqar_summaries["T0_MQAR"] = train_mqar_model(
        "T0_MQAR", RoPETransformerLM(cfg_tf_mqar), cfg_tf_mqar, mqar,
        device=device, steps=2000, batch_size=48, lr=1.2e-3, warmup=150, seed=42
    )

    cfg_ds_mqar = ModelConfig(
        vocab_size=mqar.vocab_size, d_model=192, n_layers=4, n_heads=4, d_k=16, d_v=48, d_ff=512,
        layer_types=["DF", "SC", "DF", "AV"], wy_chunk_size=32, ttt_chunk_size=16, n_slots=32,
    )
    mqar_summaries["DS_MQAR_3tier"] = train_mqar_model(
        "DS_MQAR_3tier", DeltaStreamLM(cfg_ds_mqar), cfg_ds_mqar, mqar,
        device=device, steps=2000, batch_size=48, lr=2.2e-3, warmup=150, seed=42
    )

    cfg_df_mqar = ModelConfig(
        vocab_size=mqar.vocab_size, d_model=192, n_layers=4, n_heads=4, d_k=16, d_v=48, d_ff=512,
        layer_types=["DF", "DF", "DF", "DF"], wy_chunk_size=32,
    )
    mqar_summaries["DS_MQAR_pureDF"] = train_mqar_model(
        "DS_MQAR_pureDF", DeltaStreamLM(cfg_df_mqar), cfg_df_mqar, mqar,
        device=device, steps=2000, batch_size=48, lr=2.2e-3, warmup=150, seed=42
    )

    summary_path = ROOT / "results" / "training_summary.json"
    summary_path.write_text(
        json.dumps({"corpus": source_name, "lm": lm_summaries, "mqar": mqar_summaries}, indent=2),
        encoding="utf-8",
    )
    print(f"\nTraining complete! Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
