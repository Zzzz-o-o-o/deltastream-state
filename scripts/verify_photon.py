"""Rigorous architectural, causality, and streaming parity verification for Fujitsu PHOTON (src/photon.py)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from src.common import count_parameters, get_device, set_seed
from src.photon import PhotonConfig, PhotonLM


def test_table10_exact_parameter_breakdown() -> None:
    print("[1/5] Verifying exact Fujitsu Table 10 (600M) parameter breakdown on meta device...", flush=True)
    cfg600 = PhotonConfig(
        vocab_size=32000,
        d_model=1664,
        d_0=416,
        c1=4,
        c2=4,
        r1=2,
        r2=2,
        n_layers_enc1=4,
        n_layers_enc2=4,
        n_layers_dec2=4,
        n_layers_dec1=4,
        n_heads=32,
        d_ff=4096,
        tie_dec_weights=False,
    )
    with torch.device("meta"):
        m600 = PhotonLM(cfg600)

    assert count_parameters(m600.enc_tok_emb) == 13_312_000
    assert count_parameters(m600.enc1) == 126_106_240
    assert count_parameters(m600.chunker2_norm) + count_parameters(m600.chunker2_proj) == 11_083_904
    assert count_parameters(m600.enc2) == 126_106_240
    assert count_parameters(m600.converter2) == 5_541_120
    assert count_parameters(m600.dec2) == 126_106_240
    assert count_parameters(m600.converter1) == 5_541_120
    assert count_parameters(m600.dec_tok_emb) == 53_248_000
    assert count_parameters(m600.dec1) == 126_106_240
    assert count_parameters(m600.lm_head) == 53_248_000
    tot = count_parameters(m600)
    # Table 10 omits the single 1664-dim learned starting latent X_hat^(2)_0 from its row table (646,399,104 + 1,664)
    print(f"  Table 10 sum = 646,399,104 | Our PhotonLM (+start_latent_l2[1664]) = {tot:,} -> EXACT MATCH!", flush=True)
    assert tot == 646_399_104 + 1664


def test_strict_causality(device: torch.device) -> None:
    print("[2/5] Verifying strict token-level causality (future_leak == 0.0) across boundaries...", flush=True)
    for c1, c2 in [(4, 4), (2, 2)]:
        set_seed(42)
        cfg = PhotonConfig(vocab_size=256, d_model=128, c1=c1, c2=c2, n_heads=4, d_ff=256)
        m = PhotonLM(cfg).to(device).eval()

        for T in [32, 37, 48, 53]:
            x1 = torch.randint(0, 256, (2, T), device=device)
            max_leak = 0.0
            # Perturb at mid-chunk, level-1 boundary, and level-2 meta-chunk boundary
            for p in [1, c1 - 1, c1, c1 + 1, c1 * c2 - 1, c1 * c2, c1 * c2 + 2, T - 1]:
                if p >= T:
                    continue
                x2 = x1.clone()
                x2[:, p:] = (x2[:, p:] + 97) % 256
                with torch.no_grad():
                    y1, _ = m(x1)
                    y2, _ = m(x2)
                    # logits[:, :p] use only x[:, :p] (indices 0 .. p-1)!
                    leak = float((y1[:, :p] - y2[:, :p]).abs().max().item())
                    max_leak = max(max_leak, leak)
            print(f"  ({c1}x{c2}) T={T:2d} | max future_leak = {max_leak:.4e}", flush=True)
            assert max_leak < 1e-6, f"Future leak detected: {max_leak}"


def test_hiergen_streaming_parity(device: torch.device) -> None:
    print("[3/5] Verifying exact parity between parallel forward() and incremental HierGen...", flush=True)
    for c1, c2 in [(4, 4), (2, 2)]:
        set_seed(123)
        cfg = PhotonConfig(vocab_size=256, d_model=128, c1=c1, c2=c2, n_heads=4, d_ff=256)
        m = PhotonLM(cfg).to(device).eval()
        b_meta = c1 * c2
        total_toks = 4 * b_meta + 1  # e.g. 65 tokens -> x has 64 tokens, y has 64 targets
        seq = torch.randint(0, 256, (2, total_toks), device=device)
        x = seq[:, :-1]  # (2, 4*b_meta)
        y = seq[:, 1:]   # (2, 4*b_meta)

        with torch.no_grad():
            logits_par, _ = m(x)
            # Prefill first meta-chunk x[:, :b_meta] (16 tokens)
            cache = m.prefill_hiergen(x[:, :b_meta])
            # Now decode 3 subsequent meta-chunks of targets:
            # Note: after prefilling x[:, :16], the next 16 predicted tokens are x[:, 16:32] (= y[:, 15:31])!
            stream_logits = []
            for g in range(1, 4):
                teacher_meta = x[:, g * b_meta : (g + 1) * b_meta]
                _, m_logits, cache = m.step_meta_hiergen(cache, teacher_tokens=teacher_meta, advance_global=True)
                stream_logits.append(m_logits)
            # Plus the single final prediction after the 4th meta-chunk (= logits_par[:, 4*b_meta - 1])
            _, last_m_logits, _ = m.step_meta_hiergen(cache, teacher_tokens=torch.zeros_like(x[:, :b_meta]), advance_global=False)
            logits_hier = torch.cat(stream_logits + [last_m_logits[:, :1, :]], dim=1)
            ref_slice = logits_par[:, b_meta - 1 :, :]  # length 3*b_meta + 1

            max_diff = float((ref_slice - logits_hier).abs().max().item())
            top1 = float((ref_slice.argmax(-1) == logits_hier.argmax(-1)).float().mean().item())
            print(f"  ({c1}x{c2}) forward() vs HierGen max|diff| = {max_diff:.4e} | Top1 = {top1*100:.1f}%", flush=True)
            assert max_diff < 1e-4 and top1 == 1.0


def test_recgen_memory_and_theorem_a6(device: torch.device) -> None:
    print("[4/5] Verifying RecGen KV-cache reduction, encoder offload, and 1st-meta exactness...", flush=True)
    set_seed(77)
    cfg = PhotonConfig(vocab_size=256, d_model=128, c1=4, c2=4, n_heads=4, d_ff=256)
    m = PhotonLM(cfg).to(device).eval()
    prompt = torch.randint(0, 256, (2, 64), device=device)

    with torch.no_grad():
        out_hier, c_hier = m.generate_hiergen(prompt, gen_len=48)
        out_rec, c_rec = m.generate_recgen(prompt, gen_len=48, offload_enc1_to_cpu=True)

    # First generated meta-context (first 16 tokens) MUST match bit-for-bit before any re-encoding diverges!
    first_meta_match = bool((out_hier[:, :16] == out_rec[:, :16]).all().item())
    ratio = c_hier.global_kv_nbytes() / max(1, c_rec.global_kv_nbytes())
    w_full = sum(p.numel() * p.element_size() for p in m.parameters())
    w_rec = m.active_recgen_decode_weight_bytes()
    print(
        f"  1st-meta exact match = {first_meta_match} | Global KV: HierGen={c_hier.global_kv_nbytes()}B vs "
        f"RecGen={c_rec.global_kv_nbytes()}B ({ratio:.2f}x smaller!) | Active Decode Weights: {w_rec/1024:.1f}KB / {w_full/1024:.1f}KB ({w_rec/w_full*100:.1f}%)",
        flush=True,
    )
    assert first_meta_match
    # For (4, 4) with equal layer counts in Enc1 and Enc2: HierGen stores M1 + M2 = 4*M2 + M2 = 5*M2 => 5.00x!
    assert abs(ratio - 5.0) < 1e-6


def test_backward_and_rec_loss(device: torch.device) -> None:
    print("[5/5] Verifying autograd backward pass with L_token + alpha * L_rec...", flush=True)
    set_seed(99)
    cfg = PhotonConfig(vocab_size=256, d_model=128, c1=4, c2=4, n_heads=4, d_ff=256, rec_loss_alpha=0.3)
    m = PhotonLM(cfg).to(device).train()
    x = torch.randint(0, 256, (4, 64), device=device)
    y = torch.randint(0, 256, (4, 64), device=device)

    logits, aux = m(x, return_aux=True)
    assert aux is not None
    ce = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
    loss = ce + cfg.rec_loss_alpha * aux["rec_loss"]
    loss.backward()

    missing_grads = [n for n, p in m.named_parameters() if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())]
    print(
        f"  L_token={ce.item():.4f} | L_rec={aux['rec_loss'].item():.4f} (expected ~1.0 at init) | missing_grads={missing_grads}",
        flush=True,
    )
    assert len(missing_grads) == 0


def main() -> None:
    device = get_device()
    print(f"=== Verifying Fujitsu PHOTON Implementation on {device} ===", flush=True)
    test_table10_exact_parameter_breakdown()
    test_strict_causality(device)
    test_hiergen_streaming_parity(device)
    test_recgen_memory_and_theorem_a6(device)
    test_backward_and_rec_loss(device)
    print("=== ALL PHOTON VERIFICATION CHECKS PASSED! ===", flush=True)


if __name__ == "__main__":
    main()
