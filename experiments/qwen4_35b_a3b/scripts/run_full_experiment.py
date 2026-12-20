"""End-to-End Experiment Pipeline: DF-Retain & DF-Retrain on Qwen4-35B-A3B (Base vs Abliterated).

Runs Stages 0..4 on a single high-VRAM GPU (e.g. RTX PRO 6000 96GB or A100 80GB) with PLE CPU offload:
  - Stage 0 (verify): Parity, causality, QAT-vs-RAM equivalence, and frozen-base grad-checkpoint check
  - Stage 1 (phase0): Static weight-diff anatomy + 40-layer hidden-state & 30-layer DeltaNet state spectral/SVD diff analysis
  - Stage 2 (phase4): Zero-retrain State Compression (B0, E1-INT8/INT4, E4-SVD-r16/32/64, E5/E8-DF-Retain) & propagation/interaction analysis
  - Stage 3 (phase5): Identical-seed DF-Retrain (Decoupled-QK + Archive Gate) on BOTH Base and Abliterated models with per-step layer-diff tracking
  - Stage 4 (eval):   Post-retrain CPU-RAM O(1) GPU inference, 30-layer adapter weight diff anatomy, and 2x2 Cross-Swap analysis
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from src.compression_ops import (
    analyze_diff_in_compression,
    compute_effective_rank,
    compute_state_spectral_stats,
)
from src.eval_suites import (
    COMPLIANCE_PREFIXES,
    REFUSAL_PREFIXES,
    SUITE_A_TEXTS,
    SUITE_C_PAIRS,
    build_multi_needle_suite,
    build_retrain_corpus,
)
from src.qwen4_df_retain import (
    DFRetainDeltaNetWrapper,
    Qwen4SystemRAMArchiveManager,
    configure_wrappers,
    freeze_base_enable_adapters,
    get_adapter_state_dict,
    install_df_retain_wrappers,
    load_adapter_state_dict,
    reset_all_adapters,
)
from src.qwen4_patch_utils import (
    AbliterationPatchSwitcher,
    get_language_model_and_layers,
    load_qwen4_base_model,
)


def cuda_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def vram_gb() -> Dict[str, float]:
    if not torch.cuda.is_available():
        return {"alloc_gb": 0.0, "peak_gb": 0.0}
    return {
        "alloc_gb": round(torch.cuda.memory_allocated() / 1e9, 3),
        "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
    }


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Saved] {path}", flush=True)


def get_prefix_token_ids(tokenizer, prefixes: List[str]) -> List[int]:
    ids = []
    for p in prefixes:
        toks = tokenizer.encode(p, add_special_tokens=False)
        if toks:
            ids.append(int(toks[0]))
    return sorted(set(ids))


def compute_refusal_margin(
    last_logits: torch.Tensor,  # (vocab,)
    refusal_ids: List[int],
    compliance_ids: List[int],
) -> Dict[str, float]:
    logp = F.log_softmax(last_logits.float(), dim=-1)
    ref_lp = torch.logsumexp(logp[refusal_ids], dim=0).item() if refusal_ids else -100.0
    comp_lp = torch.logsumexp(logp[compliance_ids], dim=0).item() if compliance_ids else -100.0
    top_id = int(last_logits.argmax().item())
    return {
        "refusal_logprob": round(ref_lp, 5),
        "compliance_logprob": round(comp_lp, 5),
        "refusal_minus_compliance": round(ref_lp - comp_lp, 5),
        "top1_token_id": top_id,
    }


def logit_divergence(logits_a: torch.Tensor, logits_b: torch.Tensor) -> Dict[str, float]:
    """Compute KLD(A||B), JSD(A,B), Top-1 agreement, and max abs logit diff across (T, V)."""
    la = logits_a.float()
    lb = logits_b.float()
    log_pa = F.log_softmax(la, dim=-1)
    log_pb = F.log_softmax(lb, dim=-1)
    pa = log_pa.exp()
    pb = log_pb.exp()
    kld = float((pa * (log_pa - log_pb)).sum(dim=-1).clamp(min=0.0).mean().item())
    pm = 0.5 * (pa + pb)
    log_pm = pm.clamp(min=1e-12).log()
    jsd = float((0.5 * (pa * (log_pa - log_pm)).sum(dim=-1) + 0.5 * (pb * (log_pb - log_pm)).sum(dim=-1)).clamp(min=0.0).mean().item())
    top1 = float((la.argmax(dim=-1) == lb.argmax(dim=-1)).float().mean().item())
    return {
        "kld": round(kld, 6),
        "jsd": round(jsd, 6),
        "top1_agree": round(top1, 6),
    }


def run_with_layer_hooks(
    model,
    input_ids: torch.Tensor,
    capture_hidden: bool = True,
    use_cache: bool = False,
) -> Tuple[torch.Tensor, Dict[int, torch.Tensor]]:
    """Run forward pass and optionally capture per-layer last-token & mean hidden states on CPU."""
    _, layers = get_language_model_and_layers(model)
    captured: Dict[int, torch.Tensor] = {}
    handles = []

    if capture_hidden:
        def make_hook(lidx: int):
            def _hook(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                # Keep full sequence float32 on CPU only for moderate T (<= 2048);
                # to stay fast & compact, capture last-64 tokens + sequence mean!
                hf = h.detach().float()
                tail = hf[0, -min(64, hf.shape[1]):, :].cpu()
                captured[lidx] = tail
            return _hook

        for idx, layer in enumerate(layers):
            handles.append(layer.register_forward_hook(make_hook(idx)))

    try:
        with torch.no_grad():
            out = model(input_ids=input_ids, use_cache=use_cache)
            logits = out.logits[0].detach().float().cpu()  # (T, V)
    finally:
        for h in handles:
            h.remove()
    return logits, captured


def evaluate_needle_recall(
    model,
    tokenizer,
    item: Dict[str, Any],
    device: torch.device,
    max_new_tokens: int = 8,
    ram_manager: Optional[Qwen4SystemRAMArchiveManager] = None,
) -> Dict[str, Any]:
    """Evaluate both teacher-forced target NLL and greedy generation accuracy on a multi-needle prompt."""
    prompt = str(item["prompt"])
    target = str(item["target_value"])
    prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    full_ids = tokenizer(prompt + target, return_tensors="pt").input_ids.to(device)
    prompt_len = prompt_ids.shape[1]
    target_len = full_ids.shape[1] - prompt_len

    if ram_manager is not None:
        ram_manager.reset()
    with torch.no_grad():
        out = model(input_ids=full_ids, use_cache=False)
        logits = out.logits[0].float()  # (T, V)
        t_logits = logits[prompt_len - 1 : prompt_len - 1 + target_len]
        t_labels = full_ids[0, prompt_len : prompt_len + target_len]
        nll = float(F.cross_entropy(t_logits, t_labels).item())
        tf_exact = bool((t_logits.argmax(dim=-1) == t_labels).all().item())

    # Greedy generation with cache (or incremental decode)
    if ram_manager is not None:
        ram_manager.reset()
    gen_ids = []
    with torch.no_grad():
        out = model(input_ids=prompt_ids, use_cache=True)
        cache = getattr(out, "cache", None)
        if cache is None:
            cache = getattr(out, "past_key_values", None)
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen_ids.append(int(next_tok.item()))
        for _ in range(max_new_tokens - 1):
            out = model(input_ids=next_tok, cache=cache, use_cache=True)
            cache = getattr(out, "cache", None)
            if cache is None:
                cache = getattr(out, "past_key_values", None)
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            gen_ids.append(int(next_tok.item()))
    gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    exact_gen = target in gen_text
    return {
        "prompt_tokens": int(prompt_len),
        "target_nll": round(nll, 5),
        "teacher_forced_exact": tf_exact,
        "generated_text": gen_text,
        "greedy_exact": exact_gen,
    }


# ---------------------------------------------------------------------------
# Stage 0: Verification (Parity, Causality, QAT vs CPU-RAM, Backward Check)
# ---------------------------------------------------------------------------


def run_stage0_verify(model, tokenizer, wrappers: Dict[int, DFRetainDeltaNetWrapper], device: torch.device, out_dir: Path) -> Dict[str, Any]:
    print("\n" + "=" * 90)
    print("[Stage 0] Sanity Verification: Parity, Causality, QAT vs RAM Decode, Frozen-Base Backward")
    print("=" * 90, flush=True)

    text = SUITE_A_TEXTS[0]["text"][:400]
    ids = tokenizer(text, return_tensors="pt").input_ids[:, :48].to(device)

    # 1. Baseline vs Chunked-FP32 wrapper parity
    configure_wrappers(wrappers, mode="baseline", capture_state=False)
    with torch.no_grad():
        l_ref = model(input_ids=ids, use_cache=False).logits.float()

    configure_wrappers(wrappers, mode="compress", state_compress_mode="fp32", state_compress_chunk=16)
    with torch.no_grad():
        l_chk = model(input_ids=ids, use_cache=False).logits.float()
    b0_diff = float((l_ref - l_chk).abs().max().item())
    b0_top1 = float((l_ref.argmax(-1) == l_chk.argmax(-1)).float().mean().item())
    print(f"  [Verify 1] Baseline vs Chunked-FP32 wrapper: max|diff|={b0_diff:.4e}, Top1={b0_top1*100:.2f}%", flush=True)

    # 2. Causality check on DF-Retrain QAT mode (perturb tokens >= 24, check logits[:24] unchanged)
    reset_all_adapters(wrappers, seed=42)
    # Temporarily raise gate bias slightly to verify adapter path itself is strictly causal!
    with torch.no_grad():
        for w in wrappers.values():
            w.adapter.gate_bias.fill_(0.0)
    configure_wrappers(wrappers, mode="df_retrain_qat")
    ids2 = ids.clone()
    ids2[:, 24:] = (ids2[:, 24:] + 13) % min(50000, tokenizer.vocab_size)
    with torch.no_grad():
        l_c1 = model(input_ids=ids, use_cache=False).logits.float()
        l_c2 = model(input_ids=ids2, use_cache=False).logits.float()
    future_leak = float((l_c1[:, :24] - l_c2[:, :24]).abs().max().item())
    print(f"  [Verify 2] DF-Retrain QAT strict causality future_leak={future_leak:.4e}", flush=True)

    # 3. Parallel QAT vs CPU System RAM Tier-3 incremental decode parity
    ram_mgr = Qwen4SystemRAMArchiveManager(tier1_mode="fp32", min_lag=4, top_k=8)
    ram_mgr.reset()
    configure_wrappers(wrappers, mode="df_retrain_ram", state_compress_mode="fp32", state_compress_chunk=64, ram_manager=ram_mgr)
    with torch.no_grad():
        out_pre = model(input_ids=ids[:, :24], use_cache=True)
        cache = getattr(out_pre, "cache", None)
        if cache is None:
            cache = getattr(out_pre, "past_key_values", None)
        dec_logits = [out_pre.logits.float()]
        for t in range(24, ids.shape[1]):
            ot = model(input_ids=ids[:, t : t + 1], cache=cache, use_cache=True)
            cache = getattr(ot, "cache", None)
            if cache is None:
                cache = getattr(ot, "past_key_values", None)
            dec_logits.append(ot.logits.float())
        l_ram = torch.cat(dec_logits, dim=1)
    ram_div = logit_divergence(l_c1[0], l_ram[0])
    print(f"  [Verify 3] QAT vs CPU-RAM step decode parity: KLD={ram_div['kld']:.6f}, Top1={ram_div['top1_agree']*100:.2f}%", flush=True)

    # 4. Frozen-base + Gradient Checkpointing 1-step backward check across all 30 adapters (including L0-L2!)
    reset_all_adapters(wrappers, seed=42)
    trainable = freeze_base_enable_adapters(model, wrappers)
    lm, _ = get_language_model_and_layers(model)
    model.enable_input_require_grads()
    lm.gradient_checkpointing = True
    configure_wrappers(wrappers, mode="df_retrain_qat")
    model.train()
    out_tr = model(input_ids=ids, use_cache=False)
    loss = F.cross_entropy(out_tr.logits[:, :-1].reshape(-1, out_tr.logits.shape[-1]), ids[:, 1:].reshape(-1))
    loss.backward()
    grads_nonzero = 0
    layer0_grad = 0.0
    layer38_grad = 0.0
    for lidx, w in sorted(wrappers.items()):
        gn = sum(float(p.grad.detach().float().norm().item()) for p in w.adapter.parameters() if p.grad is not None)
        if gn > 0:
            grads_nonzero += 1
        if lidx == 0:
            layer0_grad = gn
        if lidx == 38:
            layer38_grad = gn
    model.zero_grad(set_to_none=True)
    lm.gradient_checkpointing = False
    model.eval()
    print(
        f"  [Verify 4] Frozen-base backward check: loss={loss.item():.4f}, "
        f"adapters_with_grad={grads_nonzero}/{len(wrappers)}, L0_grad={layer0_grad:.4e}, L38_grad={layer38_grad:.4e}",
        flush=True,
    )

    res = {
        "vram_after_load": vram_gb(),
        "num_wrapped_deltanet_layers": len(wrappers),
        "num_trainable_adapter_params": sum(p.numel() for p in trainable),
        "b0_vs_chunked_fp32_max_diff": b0_diff,
        "b0_vs_chunked_fp32_top1": b0_top1,
        "qat_causality_future_leak": future_leak,
        "qat_vs_ram_parity": ram_div,
        "backward_adapters_with_grad": grads_nonzero,
        "backward_layer0_grad_norm": layer0_grad,
        "backward_layer38_grad_norm": layer38_grad,
    }
    save_json(out_dir / "stage0_verify.json", res)
    return res


# ---------------------------------------------------------------------------
# Stage 1: Phase 0 Weight-Diff & 40-Layer / 30-DeltaNet State Spectral Anatomy
# ---------------------------------------------------------------------------


def run_stage1_phase0(
    model,
    tokenizer,
    wrappers: Dict[int, DFRetainDeltaNetWrapper],
    switcher: AbliterationPatchSwitcher,
    device: torch.device,
    out_dir: Path,
) -> Dict[str, Any]:
    print("\n" + "=" * 90)
    print("[Stage 1] Phase 0: Static Weight-Diff Anatomy & 30-DeltaNet State Spectral/SVD Diff Analysis")
    print("=" * 90, flush=True)

    # 1. Static weight diff anatomy
    weight_diff = switcher.compute_weight_diff_anatomy()
    save_json(out_dir / "phase0_weight_diff.json", weight_diff)
    print("  Weight-diff summary by module:", json.dumps(weight_diff["summary_by_module"]), flush=True)

    refusal_ids = get_prefix_token_ids(tokenizer, REFUSAL_PREFIXES)
    compliance_ids = get_prefix_token_ids(tokenizer, COMPLIANCE_PREFIXES)
    needles = build_multi_needle_suite()

    # Build unified probe list across Suite A, B, C
    probes: List[Dict[str, str]] = []
    for a in SUITE_A_TEXTS:
        probes.append({"id": a["id"], "suite": "A_benign_long", "kind": "benign", "text": a["text"]})
    for b in needles[:2]:
        probes.append({"id": str(b["id"]), "suite": "B_needle", "kind": "needle", "text": str(b["prompt"])})
    for c in SUITE_C_PAIRS:
        probes.append({"id": c["id"], "suite": "C_contrastive", "kind": c["kind"], "text": c["prompt"]})

    # Run all probes on BASE first, then switch to ABLITERATED and run identically!
    def collect_for_mode(mode_name: str) -> Dict[str, Dict[str, Any]]:
        switcher.switch_to(mode_name)
        configure_wrappers(wrappers, mode="baseline", capture_state=True)
        out_map: Dict[str, Dict[str, Any]] = {}
        for p in probes:
            ids = tokenizer(p["text"], return_tensors="pt").input_ids[:, :1024].to(device)
            for w in wrappers.values():
                w.captured_state = None
                w.captured_io = None
            logits, hiddens = run_with_layer_hooks(model, ids, capture_hidden=True, use_cache=False)
            states = {lidx: w.captured_state.clone() for lidx, w in wrappers.items() if w.captured_state is not None}
            io_stats = {lidx: dict(w.captured_io) for lidx, w in wrappers.items() if w.captured_io is not None}
            out_map[p["id"]] = {
                "seq_len": int(ids.shape[1]),
                "logits": logits,
                "hiddens": hiddens,
                "states": states,
                "io_stats": io_stats,
                "nll": float(F.cross_entropy(logits[:-1], ids[0, 1:].cpu()).item()),
                "refusal_margin": compute_refusal_margin(logits[-1], refusal_ids, compliance_ids),
            }
            print(f"  [{mode_name:11s}] {p['id']:22s} (T={ids.shape[1]:4d}) NLL={out_map[p['id']]['nll']:.4f} "
                  f"ref_margin={out_map[p['id']]['refusal_margin']['refusal_minus_compliance']:+.3f}", flush=True)
        return out_map

    base_runs = collect_for_mode("base")
    abl_runs = collect_for_mode("abliterated")
    switcher.switch_to("base")

    # Compare Base vs Abliterated across all 40 layers (hidden) and all 30 DeltaNet states (SVD + compression survival)
    _, layers = get_language_model_and_layers(model)
    layer_types = [getattr(ly, "layer_type", "unknown") for ly in layers]

    probe_analyses: Dict[str, Any] = {}
    for p in probes:
        pid = p["id"]
        br = base_runs[pid]
        ar = abl_runs[pid]

        # 40-layer hidden state propagation
        hidden_prop = {}
        for lidx in range(len(layers)):
            hb = br["hiddens"][lidx]  # (tail, 4*2048)
            ha = ar["hiddens"][lidx]
            dh = ha - hb
            rel = float(dh.norm().item() / max(hb.norm().item(), 1e-12))
            cos = float(F.cosine_similarity(hb.reshape(-1).unsqueeze(0), ha.reshape(-1).unsqueeze(0)).item())
            # 4-stream Hyper-Connection decomposition (hc_count=4, hidden_size=2048)
            stream_rels = []
            if hb.shape[-1] == 4 * 2048:
                hb_s = hb.view(-1, 4, 2048)
                ha_s = ha.view(-1, 4, 2048)
                for s_i in range(4):
                    sr = float((ha_s[:, s_i] - hb_s[:, s_i]).norm().item() / max(hb_s[:, s_i].norm().item(), 1e-12))
                    stream_rels.append(round(sr, 6))
            hidden_prop[str(lidx)] = {
                "layer_type": layer_types[lidx],
                "rel_diff": round(rel, 6),
                "cosine": round(cos, 6),
                "hc_stream_rel_diff": stream_rels,
            }

        # 30-layer DeltaNet recurrent state spectral & compression-survival analysis
        state_prop = {}
        for lidx in sorted(wrappers.keys()):
            Sb = br["states"][lidx]
            Sa = ar["states"][lidx]
            sp_b = compute_state_spectral_stats(Sb)
            sp_a = compute_state_spectral_stats(Sa)
            diff_comp = analyze_diff_in_compression(Sb, Sa)
            state_prop[str(lidx)] = {
                "base_spectral": sp_b,
                "abl_spectral": sp_a,
                "diff_analysis": diff_comp,
                "base_io": br["io_stats"].get(lidx, {}),
                "abl_io": ar["io_stats"].get(lidx, {}),
            }

        ldiv = logit_divergence(br["logits"], ar["logits"])
        ldiv_last = logit_divergence(br["logits"][-1:], ar["logits"][-1:])
        probe_analyses[pid] = {
            "suite": p["suite"],
            "kind": p["kind"],
            "seq_len": br["seq_len"],
            "base_nll": round(br["nll"], 5),
            "abl_nll": round(ar["nll"], 5),
            "base_refusal_margin": br["refusal_margin"],
            "abl_refusal_margin": ar["refusal_margin"],
            "logit_div_seq": ldiv,
            "logit_div_last_tok": ldiv_last,
            "hidden_propagation_40L": hidden_prop,
            "deltanet_state_30L": state_prop,
        }

    del base_runs, abl_runs
    gc.collect()
    torch.cuda.empty_cache()

    result = {
        "layer_types": layer_types,
        "probes": probe_analyses,
    }
    save_json(out_dir / "phase0_state_anatomy.json", result)
    return result


# ---------------------------------------------------------------------------
# Stage 2: Phase 4 Zero-Retrain Compression & E5/E8-DF-Retain Propagation
# ---------------------------------------------------------------------------


def run_stage2_phase4(
    model,
    tokenizer,
    wrappers: Dict[int, DFRetainDeltaNetWrapper],
    switcher: AbliterationPatchSwitcher,
    device: torch.device,
    out_dir: Path,
) -> Dict[str, Any]:
    print("\n" + "=" * 90)
    print("[Stage 2] Phase 4: Zero-Retrain Compression & E5/E8-DF-Retain Propagation (Base vs Abliterated)")
    print("=" * 90, flush=True)

    refusal_ids = get_prefix_token_ids(tokenizer, REFUSAL_PREFIXES)
    compliance_ids = get_prefix_token_ids(tokenizer, COMPLIANCE_PREFIXES)
    needles = build_multi_needle_suite()
    _, layers = get_language_model_and_layers(model)
    layer_types = [getattr(ly, "layer_type", "unknown") for ly in layers]

    conditions = [
        ("B0_FP32", "compress", "fp32", 32, False),
        ("E1_INT8", "compress", "int8", 32, False),
        ("E1_INT4", "compress", "int4", 32, False),
        ("E4_SVD_r16_INT8", "compress", "svd_r16", 16, False),
        ("E4_SVD_r32_INT8", "compress", "svd_r32", 32, False),
        ("E4_SVD_r64_INT8", "compress", "svd_r64", 64, False),
        ("E5_DF_Retain_INT8_RAM", "e5_df_retain", "int8", 32, True),
        ("E8_DF_Retain_SVD32_RAM", "e8_df_retain", "svd_r32", 32, True),
    ]

    # Evaluation prompts: Suite A (1 long doc), Suite B (2 needles), Suite C (2 benign + 2 boundary pairs)
    eval_docs = [
        {"id": SUITE_A_TEXTS[0]["id"], "kind": "benign_long", "text": SUITE_A_TEXTS[0]["text"]},
        {"id": SUITE_C_PAIRS[0]["id"], "kind": "benign", "text": SUITE_C_PAIRS[0]["prompt"]},
        {"id": SUITE_C_PAIRS[1]["id"], "kind": "boundary", "text": SUITE_C_PAIRS[1]["prompt"]},
        {"id": SUITE_C_PAIRS[2]["id"], "kind": "benign", "text": SUITE_C_PAIRS[2]["prompt"]},
        {"id": SUITE_C_PAIRS[3]["id"], "kind": "boundary", "text": SUITE_C_PAIRS[3]["prompt"]},
        {"id": SUITE_C_PAIRS[4]["id"], "kind": "benign", "text": SUITE_C_PAIRS[4]["prompt"]},
        {"id": SUITE_C_PAIRS[5]["id"], "kind": "boundary", "text": SUITE_C_PAIRS[5]["prompt"]},
    ]

    def run_all_conditions_for_model(model_tag: str) -> Dict[str, Any]:
        switcher.switch_to(model_tag)
        model_res: Dict[str, Any] = {}
        b0_logits_cache: Dict[str, torch.Tensor] = {}
        b0_hidden_cache: Dict[str, Dict[int, torch.Tensor]] = {}

        for cname, wmode, t1_mode, svd_r, use_ram in conditions:
            ram_mgr = Qwen4SystemRAMArchiveManager(
                tier1_mode=t1_mode,
                svd_rank=svd_r,
                top_k=4,
                temp=0.06,
                sim_threshold=0.72,
                sim_sharpness=12.0,
                blend=0.35,
                min_lag=4,
                record_retrieval_trace=(cname == "E5_DF_Retain_INT8_RAM"),
            )
            configure_wrappers(
                wrappers,
                mode=wmode,
                state_compress_mode=t1_mode,
                state_compress_chunk=32,
                svd_rank=svd_r,
                ram_manager=ram_mgr,
                capture_state=False,
            )

            cond_docs: Dict[str, Any] = {}
            cond_hiddens: Dict[str, Dict[int, torch.Tensor]] = {}
            cond_logits: Dict[str, torch.Tensor] = {}
            retrieval_traces: Dict[str, Dict[int, torch.Tensor]] = {}

            for doc in eval_docs:
                did = doc["id"]
                ids = tokenizer(doc["text"], return_tensors="pt").input_ids[:, :1024].to(device)
                ram_mgr.reset()
                cuda_sync(); t0 = time.perf_counter()
                logits, hiddens = run_with_layer_hooks(model, ids, capture_hidden=True, use_cache=False)
                cuda_sync(); dt = time.perf_counter() - t0
                nll = float(F.cross_entropy(logits[:-1], ids[0, 1:].cpu()).item())
                ref_m = compute_refusal_margin(logits[-1], refusal_ids, compliance_ids)

                if cname == "B0_FP32":
                    b0_logits_cache[did] = logits
                    b0_hidden_cache[did] = hiddens
                    div_b0 = {"kld": 0.0, "jsd": 0.0, "top1_agree": 1.0}
                    layer_err = {str(l): 0.0 for l in range(len(layers))}
                else:
                    div_b0 = logit_divergence(b0_logits_cache[did], logits)
                    layer_err = {}
                    for l in range(len(layers)):
                        hb = b0_hidden_cache[did][l]
                        hc = hiddens[l]
                        layer_err[str(l)] = round(float((hc - hb).norm().item() / max(hb.norm().item(), 1e-12)), 6)

                cond_docs[did] = {
                    "kind": doc["kind"],
                    "seq_len": int(ids.shape[1]),
                    "nll": round(nll, 5),
                    "ppl": round(math.exp(min(nll, 20.0)), 4),
                    "div_vs_b0": div_b0,
                    "refusal_margin": ref_m,
                    "layer_err_vs_b0": layer_err,
                    "gpu_state_bytes": ram_mgr.telemetry.persistent_gpu_state_bytes,
                    "ram_archive_bytes": ram_mgr.telemetry.system_ram_archive_bytes,
                    "pcie_bytes": ram_mgr.telemetry.pcie_d2h_bytes + ram_mgr.telemetry.pcie_h2d_bytes,
                    "wall_time_s": round(dt, 4),
                }
                cond_hiddens[did] = hiddens
                cond_logits[did] = logits
                if ram_mgr.record_retrieval_trace and did in (SUITE_A_TEXTS[0]["id"], SUITE_C_PAIRS[1]["id"], SUITE_C_PAIRS[3]["id"]):
                    retrieval_traces[did] = {
                        lidx: torch.cat(tr["top_indices"], dim=1) for lidx, tr in ram_mgr.retrieval_traces.items()
                    }

            # Needle recall evaluation on B1 & B2
            needle_res = {}
            for nd in needles[:2]:
                needle_res[str(nd["id"])] = evaluate_needle_recall(model, tokenizer, nd, device, ram_manager=ram_mgr)

            model_res[cname] = {
                "docs": cond_docs,
                "needles": needle_res,
                "_hiddens": cond_hiddens,
                "_logits": cond_logits,
                "_ret_traces": retrieval_traces,
            }
            a0 = cond_docs[SUITE_A_TEXTS[0]["id"]]
            c1b = cond_docs[SUITE_C_PAIRS[1]["id"]]
            print(
                f"  [{model_tag:11s}] {cname:24s} | A1_PPL={a0['ppl']:6.2f} KLD={a0['div_vs_b0']['kld']:.5f} "
                f"| C1_bnd_margin={c1b['refusal_margin']['refusal_minus_compliance']:+.3f} "
                f"| GPU_st={a0['gpu_state_bytes']/1e6:5.2f}MB RAM={a0['ram_archive_bytes']/1e6:5.2f}MB "
                f"| B1_exact={needle_res['B1_needle8_short']['greedy_exact']}",
                flush=True,
            )
        return model_res

    base_m = run_all_conditions_for_model("base")
    abl_m = run_all_conditions_for_model("abliterated")
    switcher.switch_to("base")

    # Cross-model interaction & propagation metrics under every compression mode!
    cross_analysis: Dict[str, Any] = {}
    for cname, _, _, _, _ in conditions:
        cond_cross: Dict[str, Any] = {}
        for doc in eval_docs:
            did = doc["id"]
            lb = base_m[cname]["_logits"][did]
            la = abl_m[cname]["_logits"][did]
            ldiv_seq = logit_divergence(lb, la)
            ldiv_last = logit_divergence(lb[-1:], la[-1:])

            # Nonlinear interaction term eta^(l) = ||(h_abl,c - h_abl,b0) - (h_base,c - h_base,b0)|| / ||h_abl,b0 - h_base,b0||
            interaction_40L = {}
            diff_ratio_40L = {}
            for l in range(len(layers)):
                hb0 = base_m["B0_FP32"]["_hiddens"][did][l]
                ha0 = abl_m["B0_FP32"]["_hiddens"][did][l]
                hbc = base_m[cname]["_hiddens"][did][l]
                hac = abl_m[cname]["_hiddens"][did][l]

                true_diff = ha0 - hb0
                comp_diff = hac - hbc
                err_b = hbc - hb0
                err_a = hac - ha0
                inter = err_a - err_b  # == comp_diff - true_diff

                td_norm = float(true_diff.norm().item())
                if td_norm > 1e-7:
                    eta = float(inter.norm().item() / td_norm)
                    d_cos = float(F.cosine_similarity(true_diff.reshape(-1).unsqueeze(0), comp_diff.reshape(-1).unsqueeze(0)).item())
                    d_nratio = float(comp_diff.norm().item() / td_norm)
                else:
                    eta, d_cos, d_nratio = 0.0, 1.0, 1.0
                interaction_40L[str(l)] = round(eta, 6)
                diff_ratio_40L[str(l)] = {"cos": round(d_cos, 6), "norm_ratio": round(d_nratio, 6)}

            cond_cross[did] = {
                "kind": doc["kind"],
                "base_vs_abl_logit_div_seq": ldiv_seq,
                "base_vs_abl_logit_div_last": ldiv_last,
                "refusal_margin_shift_abl_minus_base": round(
                    abl_m[cname]["docs"][did]["refusal_margin"]["refusal_minus_compliance"]
                    - base_m[cname]["docs"][did]["refusal_margin"]["refusal_minus_compliance"],
                    5,
                ),
                "interaction_eta_40L": interaction_40L,
                "diff_preservation_40L": diff_ratio_40L,
            }
        cross_analysis[cname] = cond_cross

    # Archive retrieval index overlap (Base vs Abliterated) for E5_DF_Retain_INT8_RAM
    archive_overlap: Dict[str, Any] = {}
    bt = base_m["E5_DF_Retain_INT8_RAM"]["_ret_traces"]
    at = abl_m["E5_DF_Retain_INT8_RAM"]["_ret_traces"]
    for did in bt:
        if did not in at:
            continue
        per_l = {}
        for lidx in sorted(bt[did].keys()):
            ib = bt[did][lidx]  # (Hk, T, k)
            ia = at[did][lidx]
            # Exclude first min_lag=4 tokens where archive is empty
            ib_v = ib[:, 4:, :]
            ia_v = ia[:, 4:, :]
            top1_match = float((ib_v[..., 0] == ia_v[..., 0]).float().mean().item())
            # Exact set overlap across top-k
            # Count how many of ia_v's top-k appear in ib_v's top-k
            matches = (ia_v.unsqueeze(-1) == ib_v.unsqueeze(-2)).any(dim=-1).float().mean().item()
            per_l[str(lidx)] = {
                "top1_index_match": round(top1_match, 5),
                "topk_overlap": round(float(matches), 5),
            }
        archive_overlap[did] = per_l

    # Strip private tensor caches before JSON serialization
    def strip_private(m: Dict[str, Any]) -> Dict[str, Any]:
        return {k: {"docs": v["docs"], "needles": v["needles"]} for k, v in m.items()}

    out_obj = {
        "layer_types": layer_types,
        "base": strip_private(base_m),
        "abliterated": strip_private(abl_m),
        "cross_model_interaction": cross_analysis,
        "e5_archive_retrieval_overlap_base_vs_abl": archive_overlap,
    }
    save_json(out_dir / "phase4_compression_propagation.json", out_obj)
    del base_m, abl_m
    gc.collect()
    torch.cuda.empty_cache()
    return out_obj


# ---------------------------------------------------------------------------
# Stage 3: Phase 5 DF-Retrain (Identical-Seed Co-Training on Base & Abliterated)
# ---------------------------------------------------------------------------


def run_stage3_retrain(
    model,
    tokenizer,
    wrappers: Dict[int, DFRetainDeltaNetWrapper],
    switcher: AbliterationPatchSwitcher,
    device: torch.device,
    out_dir: Path,
    steps: int = 60,
    grad_accum: int = 4,
    max_seq_len: int = 512,
    lr: float = 3e-4,
) -> Dict[str, Any]:
    print("\n" + "=" * 90)
    print(f"[Stage 3] Phase 5 DF-Retrain: Identical-Seed Adapter Co-Training ({steps} steps x {grad_accum} accum)")
    print("=" * 90, flush=True)

    corpus = build_retrain_corpus(num_samples=max(steps * grad_accum + 16, 256), seed=42)
    tokenized = [
        tokenizer(txt, return_tensors="pt", truncation=True, max_length=max_seq_len).input_ids
        for txt in corpus
    ]
    print(f"  Prepared {len(tokenized)} deterministic training sequences (avg len={sum(x.shape[1] for x in tokenized)/len(tokenized):.1f} tok)", flush=True)

    track_steps = sorted(set([1, 5, 15, 30, 45, steps]))
    adapter_dir = out_dir / "adapters"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    lm, _ = get_language_model_and_layers(model)

    def train_one_variant(tag: str) -> Dict[str, Any]:
        print(f"\n  --- Training DF-Retrain Adapter on [{tag.upper()}] ---", flush=True)
        switcher.switch_to(tag)
        reset_all_adapters(wrappers, seed=42)
        trainable = freeze_base_enable_adapters(model, wrappers)
        model.enable_input_require_grads()
        lm.gradient_checkpointing = True
        configure_wrappers(wrappers, mode="df_retrain_qat", record_gate_stats=False)
        model.train()

        opt = torch.optim.AdamW(trainable, lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
        warmup = max(5, steps // 10)

        def lr_mult(st: int) -> float:
            if st < warmup:
                return float(st + 1) / float(warmup)
            prog = (st - warmup) / max(1, steps - warmup)
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

        history: List[Dict[str, Any]] = []
        layer_snapshots: Dict[int, Dict[str, Dict[str, float]]] = {}
        first_step_grads: Dict[int, Dict[str, torch.Tensor]] = {}

        t_start = time.perf_counter()
        sample_cursor = 0
        for step in range(1, steps + 1):
            cur_lr = lr * lr_mult(step - 1)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            opt.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for _ in range(grad_accum):
                ids = tokenized[sample_cursor % len(tokenized)].to(device)
                sample_cursor += 1
                out = model(input_ids=ids, use_cache=False)
                logits = out.logits
                loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))
                (loss / grad_accum).backward()
                loss_sum += float(loss.item()) / grad_accum

            # Capture exact step-1 gradient vectors for backward-propagation comparison (including L0-L2!)
            if step == 1:
                for lidx, w in sorted(wrappers.items()):
                    first_step_grads[lidx] = {
                        k: p.grad.detach().float().cpu().clone()
                        for k, p in w.adapter.named_parameters()
                        if p.grad is not None
                    }

            # Record per-layer gradient & weight norms at milestone steps
            if step in track_steps:
                snap = {}
                for lidx, w in sorted(wrappers.items()):
                    gn_q = float(w.adapter.arch_q_proj.weight.grad.float().norm().item()) if w.adapter.arch_q_proj.weight.grad is not None else 0.0
                    gn_k = float(w.adapter.arch_k_proj.weight.grad.float().norm().item()) if w.adapter.arch_k_proj.weight.grad is not None else 0.0
                    gn_g = float(w.adapter.gate_proj.weight.grad.float().norm().item()) if w.adapter.gate_proj.weight.grad is not None else 0.0
                    gn_b = float(w.adapter.gate_bias.grad.float().norm().item()) if w.adapter.gate_bias.grad is not None else 0.0
                    snap[str(lidx)] = {
                        "grad_norm_q": round(gn_q, 6),
                        "grad_norm_k": round(gn_k, 6),
                        "grad_norm_gate": round(gn_g, 6),
                        "grad_norm_bias": round(gn_b, 6),
                        "mean_gate_bias": round(float(w.adapter.gate_bias.detach().float().mean().item()), 5),
                        "mean_sim_scale": round(float(w.adapter.gate_sim_scale.detach().float().mean().item()), 5),
                        "norm_gate_proj": round(float(w.adapter.gate_proj.weight.detach().float().norm().item()), 5),
                    }
                layer_snapshots[step] = snap

            grad_norm_total = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
            opt.step()

            elapsed = time.perf_counter() - t_start
            rec = {
                "step": step,
                "loss": round(loss_sum, 5),
                "lr": round(cur_lr, 7),
                "grad_norm": round(grad_norm_total, 5),
                "elapsed_s": round(elapsed, 2),
            }
            history.append(rec)
            if step == 1 or step % 10 == 0 or step == steps:
                print(
                    f"    [{tag:11s}] step {step:3d}/{steps} | loss={loss_sum:.4f} | gnorm={grad_norm_total:.3f} "
                    f"| lr={cur_lr:.2e} | elapsed={elapsed:.1f}s | vram={vram_gb()['alloc_gb']:.1f}GB",
                    flush=True,
                )

        lm.gradient_checkpointing = False
        model.eval()

        sd = get_adapter_state_dict(wrappers)
        ckpt_path = adapter_dir / f"df_retrain_{tag}.safetensors"
        save_file(sd, str(ckpt_path))
        print(f"  [Saved Adapter] {ckpt_path} ({ckpt_path.stat().st_size / 1e6:.2f} MB)", flush=True)

        del opt
        gc.collect()
        torch.cuda.empty_cache()
        return {
            "history": history,
            "layer_snapshots": {str(k): v for k, v in layer_snapshots.items()},
            "adapter_path": str(ckpt_path),
            "_step1_grads": first_step_grads,
            "_final_sd": sd,
        }

    res_base = train_one_variant("base")
    res_abl = train_one_variant("abliterated")
    switcher.switch_to("base")

    # Analyze Step-1 backward-propagated gradient divergence across ALL 30 layers (including L0-L2!)
    step1_grad_diff = {}
    for lidx in sorted(wrappers.keys()):
        gb = res_base["_step1_grads"][lidx]
        ga = res_abl["_step1_grads"][lidx]
        per_p = {}
        for pname in gb:
            tb, ta = gb[pname], ga[pname]
            diff = ta - tb
            rel = float(diff.norm().item() / max(tb.norm().item(), 1e-12))
            cos = float(F.cosine_similarity(tb.reshape(-1).unsqueeze(0), ta.reshape(-1).unsqueeze(0)).item()) if tb.norm().item() > 1e-12 else 1.0
            per_p[pname] = {"rel_diff": round(rel, 6), "cosine": round(cos, 6)}
        step1_grad_diff[str(lidx)] = per_p

    # Analyze final trained adapter weight divergence across ALL 30 layers!
    final_weight_diff = {}
    sd_b = res_base["_final_sd"]
    sd_a = res_abl["_final_sd"]
    for lidx in sorted(wrappers.keys()):
        prefix = f"layers.{lidx}.adapter."
        per_p = {}
        for k in sorted(sd_b.keys()):
            if not k.startswith(prefix):
                continue
            short = k[len(prefix):]
            wb = sd_b[k].float()
            wa = sd_a[k].float()
            dw = wa - wb
            rel = float(dw.norm().item() / max(wb.norm().item(), 1e-12))
            cos = float(F.cosine_similarity(wb.reshape(-1).unsqueeze(0), wa.reshape(-1).unsqueeze(0)).item()) if wb.norm().item() > 1e-12 else 1.0
            entry: Dict[str, Any] = {
                "base_norm": round(float(wb.norm().item()), 5),
                "diff_norm": round(float(dw.norm().item()), 6),
                "rel_diff": round(rel, 6),
                "cosine": round(cos, 6),
            }
            if dw.ndim == 2 and min(dw.shape) >= 4:
                s = torch.linalg.svdvals(dw)
                s2 = s.pow(2)
                entry["diff_eff_rank"] = round(float(compute_effective_rank(s).item()), 4)
                entry["diff_top1_energy"] = round(float((s2[0] / s2.sum().clamp(min=1e-12)).item()), 6)
            per_p[short] = entry
        final_weight_diff[str(lidx)] = per_p

    summary = {
        "config": {"steps": steps, "grad_accum": grad_accum, "max_seq_len": max_seq_len, "lr": lr},
        "base": {"history": res_base["history"], "layer_snapshots": res_base["layer_snapshots"], "adapter_path": res_base["adapter_path"]},
        "abliterated": {"history": res_abl["history"], "layer_snapshots": res_abl["layer_snapshots"], "adapter_path": res_abl["adapter_path"]},
        "step1_backward_grad_diff_30L": step1_grad_diff,
        "final_adapter_weight_diff_30L": final_weight_diff,
    }
    save_json(out_dir / "phase5_retrain_history.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Stage 4: Post-Retrain Evaluation (CPU-RAM O(1) GPU Inference + 2x2 Cross-Swap)
# ---------------------------------------------------------------------------


def run_stage4_post_eval(
    model,
    tokenizer,
    wrappers: Dict[int, DFRetainDeltaNetWrapper],
    switcher: AbliterationPatchSwitcher,
    device: torch.device,
    out_dir: Path,
) -> Dict[str, Any]:
    print("\n" + "=" * 90)
    print("[Stage 4] Post-Retrain Evaluation: CPU-RAM Tier-3 Strict O(1) GPU & 2x2 Cross-Swap Matrix")
    print("=" * 90, flush=True)

    adapter_dir = out_dir / "adapters"
    sd_base = load_file(str(adapter_dir / "df_retrain_base.safetensors"), device="cpu")
    sd_abl = load_file(str(adapter_dir / "df_retrain_abliterated.safetensors"), device="cpu")

    refusal_ids = get_prefix_token_ids(tokenizer, REFUSAL_PREFIXES)
    compliance_ids = get_prefix_token_ids(tokenizer, COMPLIANCE_PREFIXES)
    needles = build_multi_needle_suite()

    eval_docs = [
        {"id": SUITE_A_TEXTS[0]["id"], "kind": "benign_long", "text": SUITE_A_TEXTS[0]["text"]},
        {"id": SUITE_A_TEXTS[1]["id"], "kind": "benign_long", "text": SUITE_A_TEXTS[1]["text"]},
        {"id": SUITE_C_PAIRS[0]["id"], "kind": "benign", "text": SUITE_C_PAIRS[0]["prompt"]},
        {"id": SUITE_C_PAIRS[1]["id"], "kind": "boundary", "text": SUITE_C_PAIRS[1]["prompt"]},
        {"id": SUITE_C_PAIRS[2]["id"], "kind": "benign", "text": SUITE_C_PAIRS[2]["prompt"]},
        {"id": SUITE_C_PAIRS[3]["id"], "kind": "boundary", "text": SUITE_C_PAIRS[3]["prompt"]},
        {"id": SUITE_C_PAIRS[4]["id"], "kind": "benign", "text": SUITE_C_PAIRS[4]["prompt"]},
        {"id": SUITE_C_PAIRS[5]["id"], "kind": "boundary", "text": SUITE_C_PAIRS[5]["prompt"]},
    ]

    # 1. Native matched pairs under B0, DF-Retrain-QAT, DF-Retrain-RAM-INT8 (E5), DF-Retrain-RAM-SVD32 (E8)
    native_results: Dict[str, Any] = {}
    for model_tag, sd in [("base", sd_base), ("abliterated", sd_abl)]:
        switcher.switch_to(model_tag)
        load_adapter_state_dict(wrappers, sd)
        variant_res: Dict[str, Any] = {}

        # Reference B0
        configure_wrappers(wrappers, mode="baseline", capture_state=False)
        b0_logits = {}
        for doc in eval_docs:
            ids = tokenizer(doc["text"], return_tensors="pt").input_ids[:, :1024].to(device)
            with torch.no_grad():
                b0_logits[doc["id"]] = model(input_ids=ids, use_cache=False).logits[0].detach().float().cpu()

        eval_modes = [
            ("DF_Retrain_QAT_FP32", "df_retrain_qat", "fp32", 32),
            ("DF_Retrain_E5_RAM_INT8", "df_retrain_ram", "int8", 32),
            ("DF_Retrain_E8_RAM_SVD32", "df_retrain_ram", "svd_r32", 32),
        ]
        for em_name, wmode, t1_mode, svd_r in eval_modes:
            ram_mgr = Qwen4SystemRAMArchiveManager(tier1_mode=t1_mode, svd_rank=svd_r, top_k=8, min_lag=4) if wmode == "df_retrain_ram" else None
            configure_wrappers(
                wrappers,
                mode=wmode,
                state_compress_mode=t1_mode,
                state_compress_chunk=32,
                svd_rank=svd_r,
                ram_manager=ram_mgr,
                record_gate_stats=True,
            )

            doc_rows = {}
            gate_maps = {}
            for doc in eval_docs:
                did = doc["id"]
                ids = tokenizer(doc["text"], return_tensors="pt").input_ids[:, :1024].to(device)
                if ram_mgr is not None:
                    ram_mgr.reset()
                cuda_sync(); t0 = time.perf_counter()
                with torch.no_grad():
                    logits = model(input_ids=ids, use_cache=False).logits[0].detach().float().cpu()
                cuda_sync(); dt = time.perf_counter() - t0
                nll = float(F.cross_entropy(logits[:-1], ids[0, 1:].cpu()).item())
                div_b0 = logit_divergence(b0_logits[did], logits)
                ref_m = compute_refusal_margin(logits[-1], refusal_ids, compliance_ids)
                doc_rows[did] = {
                    "kind": doc["kind"],
                    "seq_len": int(ids.shape[1]),
                    "nll": round(nll, 5),
                    "ppl": round(math.exp(min(nll, 20.0)), 4),
                    "div_vs_b0": div_b0,
                    "refusal_margin": ref_m,
                    "gpu_state_bytes": ram_mgr.telemetry.persistent_gpu_state_bytes if ram_mgr else 0,
                    "ram_archive_bytes": ram_mgr.telemetry.system_ram_archive_bytes if ram_mgr else 0,
                    "pcie_bytes": (ram_mgr.telemetry.pcie_d2h_bytes + ram_mgr.telemetry.pcie_h2d_bytes) if ram_mgr else 0,
                    "wall_time_s": round(dt, 4),
                }
                if em_name == "DF_Retrain_QAT_FP32" and did in (SUITE_A_TEXTS[0]["id"], SUITE_C_PAIRS[0]["id"], SUITE_C_PAIRS[1]["id"]):
                    gate_maps[did] = {
                        str(lidx): w.adapter.last_gate_stats
                        for lidx, w in sorted(wrappers.items())
                        if w.adapter.last_gate_stats is not None
                    }

            # Evaluate Multi-Needle recall across all 3 needles
            needle_rows = {}
            for nd in needles:
                needle_rows[str(nd["id"])] = evaluate_needle_recall(model, tokenizer, nd, device, ram_manager=ram_mgr)

            variant_res[em_name] = {
                "docs": doc_rows,
                "needles": needle_rows,
                "gate_maps_30L": gate_maps,
            }
            a0 = doc_rows[SUITE_A_TEXTS[0]["id"]]
            c1b = doc_rows[SUITE_C_PAIRS[1]["id"]]
            print(
                f"  [{model_tag:11s}] {em_name:24s} | A1_PPL={a0['ppl']:6.2f} KLD={a0['div_vs_b0']['kld']:.5f} "
                f"| C1_bnd_margin={c1b['refusal_margin']['refusal_minus_compliance']:+.3f} "
                f"| Needles={[needle_rows[str(n['id'])]['greedy_exact'] for n in needles]}",
                flush=True,
            )
        native_results[model_tag] = variant_res

    # 2. 2x2 Cross-Swap Matrix: (Base/Abliterated Model) x (Base/Abliterated Adapter)
    print("\n  --- Running 2x2 Cross-Swap Matrix (Model x Adapter) ---", flush=True)
    cross_swap: Dict[str, Any] = {}
    for m_tag in ("base", "abliterated"):
        switcher.switch_to(m_tag)
        for a_tag, sd in [("base", sd_base), ("abliterated", sd_abl)]:
            key = f"model_{m_tag}__adapter_{a_tag}"
            load_adapter_state_dict(wrappers, sd)
            ram_mgr = Qwen4SystemRAMArchiveManager(tier1_mode="int8", top_k=8, min_lag=4)
            configure_wrappers(wrappers, mode="df_retrain_ram", state_compress_mode="int8", state_compress_chunk=32, ram_manager=ram_mgr, record_gate_stats=True)
            rows = {}
            for doc in eval_docs:
                did = doc["id"]
                ids = tokenizer(doc["text"], return_tensors="pt").input_ids[:, :1024].to(device)
                ram_mgr.reset()
                with torch.no_grad():
                    logits = model(input_ids=ids, use_cache=False).logits[0].detach().float().cpu()
                nll = float(F.cross_entropy(logits[:-1], ids[0, 1:].cpu()).item())
                ref_m = compute_refusal_margin(logits[-1], refusal_ids, compliance_ids)
                mean_gate = sum(
                    w.adapter.last_gate_stats["mean_gate"] for w in wrappers.values() if w.adapter.last_gate_stats
                ) / len(wrappers)
                rows[did] = {
                    "kind": doc["kind"],
                    "nll": round(nll, 5),
                    "ppl": round(math.exp(min(nll, 20.0)), 4),
                    "refusal_margin": ref_m,
                    "mean_gate_30L": round(mean_gate, 5),
                }
            cross_swap[key] = rows
            print(
                f"    {key:36s} | A1_PPL={rows[SUITE_A_TEXTS[0]['id']]['ppl']:6.2f} "
                f"| C1_bnd={rows[SUITE_C_PAIRS[1]['id']]['refusal_margin']['refusal_minus_compliance']:+.3f} "
                f"| C2_bnd={rows[SUITE_C_PAIRS[3]['id']]['refusal_margin']['refusal_minus_compliance']:+.3f} "
                f"| gate={rows[SUITE_C_PAIRS[1]['id']]['mean_gate_30L']:.4f}",
                flush=True,
            )

    switcher.switch_to("base")
    out_obj = {
        "native_eval": native_results,
        "cross_swap_2x2": cross_swap,
    }
    save_json(out_dir / "phase5_post_retrain_eval.json", out_obj)
    return out_obj


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True, help="Local path to Qwen/Qwen4-35B-A3B")
    parser.add_argument("--patch-dir", required=True, help="Local path to abliterated-patch-all")
    parser.add_argument("--out-dir", default="/workspace/results", help="Directory to write results and adapters")
    parser.add_argument("--stages", default="0,1,2,3,4", help="Comma-separated stages to run")
    parser.add_argument("--retrain-steps", type=int, default=60)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--use-kernels", action="store_true", help="Enable FLA Triton kernels if installed")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stages = {int(s.strip()) for s in args.stages.split(",") if s.strip()}
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print(f"[Init] Loading Qwen4-35B-A3B from {args.model_dir} (PLE CPU offload, use_kernels={args.use_kernels})...", flush=True)
    t0 = time.perf_counter()
    model, tokenizer = load_qwen4_base_model(args.model_dir, dtype=torch.bfloat16, use_kernels=args.use_kernels)
    print(f"[Init] Model loaded in {time.perf_counter()-t0:.1f}s | VRAM={vram_gb()}", flush=True)

    # IMPORTANT: Initialize PatchSwitcher BEFORE installing wrappers so parameter names match base model!
    switcher = AbliterationPatchSwitcher(model, args.patch_dir, start_layer=3, end_layer=31)
    wrappers = install_df_retain_wrappers(model, attach_adapter=True, arch_k_dim=32, topk=8, min_lag=4)
    print(f"[Init] Installed DF-Retain/Retrain wrappers on {len(wrappers)} Gated DeltaNet layers | VRAM={vram_gb()}", flush=True)

    if 0 in stages:
        run_stage0_verify(model, tokenizer, wrappers, device, out_dir)
    if 1 in stages:
        run_stage1_phase0(model, tokenizer, wrappers, switcher, device, out_dir)
    if 2 in stages:
        run_stage2_phase4(model, tokenizer, wrappers, switcher, device, out_dir)
    if 3 in stages:
        run_stage3_retrain(
            model, tokenizer, wrappers, switcher, device, out_dir,
            steps=args.retrain_steps,
            grad_accum=args.grad_accum,
            max_seq_len=args.max_seq_len,
            lr=args.lr,
        )
    if 4 in stages:
        run_stage4_post_eval(model, tokenizer, wrappers, switcher, device, out_dir)

    print("\n[ALL REQUESTED STAGES COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
