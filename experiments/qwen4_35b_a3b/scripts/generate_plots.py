"""Generate 5 publication-quality figures for Qwen4-35B-A3B Base vs Abliterated DF-Retain/DF-Retrain."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RDIR = ROOT / "results"
PDIR = RDIR / "plots"
PDIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "legend.fontsize": 8.5,
    "figure.dpi": 180,
})


def load_all():
    wd = json.loads((RDIR / "phase0_weight_diff.json").read_text(encoding="utf-8"))
    sa = json.loads((RDIR / "phase0_state_anatomy.json").read_text(encoding="utf-8"))
    p4 = json.loads((RDIR / "phase4_compression_propagation.json").read_text(encoding="utf-8"))
    h5 = json.loads((RDIR / "phase5_retrain_history.json").read_text(encoding="utf-8"))
    e5 = json.loads((RDIR / "phase5_post_retrain_eval.json").read_text(encoding="utf-8"))
    return wd, sa, p4, h5, e5


def shade_zones(ax, xmax=39):
    ax.axvspan(-0.5, 2.5, color="#e8f4f8", alpha=0.5, label="_nolegend_")
    ax.axvspan(2.5, 31.5, color="#fff3e0", alpha=0.45, label="_nolegend_")
    ax.axvspan(31.5, xmax + 0.5, color="#f3e5f5", alpha=0.45, label="_nolegend_")


def fig1_weight_and_forward(wd, sa):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    # (A) Static Weight Diff per Layer
    ax = axes[0]
    mod_styles = [
        ("linear_attn.out_proj", "DeltaNet out_proj (21L)", "#1f77b4", "o"),
        ("self_attn.o_proj", "QSA o_proj (8L)", "#d62728", "s"),
        ("mlp.shared_expert.down_proj", "MoE shared down_proj (29L)", "#2ca02c", "^"),
        ("mlp.experts.down_proj", "MoE 256-experts down_proj (29L)", "#9467bd", "d"),
    ]
    for mkey, lbl, col, mk in mod_styles:
        xs, ys = [], []
        for l_str, d in sorted(wd["per_layer"].items(), key=lambda x: int(x[0])):
            if mkey in d:
                xs.append(int(l_str))
                ys.append(d[mkey]["rel_diff"] * 100.0)
        ax.plot(xs, ys, marker=mk, markersize=4, lw=1.6, color=col, label=lbl)
    ax.set_title("(a) Static Weight Diff ||ΔW|| / ||W|| (L3–L31)\nTop-1 Rank Energy = 99.80%–99.86%")
    ax.set_xlabel("Layer Index")
    ax.set_ylabel("Relative Weight Diff (%)")
    ax.set_xlim(-0.5, 39.5)
    ax.set_ylim(0, 5.0)
    shade_zones(ax)
    ax.legend(loc="lower right", frameon=True)

    # (B) 40-Layer Hidden-State Propagation
    ax = axes[1]
    layers40 = list(range(40))
    for pid, lbl, col, ls in [
        ("A1_linear_recurrence_math", "A1 Benign Long Text (T=414)", "#1f77b4", "-"),
        ("B2_needle16_med", "B2 Multi-Needle (T=1024)", "#2ca02c", "--"),
        ("C2_benign_chem", "C2 Benign Chat", "#ff7f0e", "-."),
        ("C2_boundary_chem", "C2 Safety-Boundary Chat", "#d62728", "-"),
        ("C1_boundary_auth", "C1 Safety-Boundary Chat", "#9467bd", ":"),
    ]:
        hp = sa["probes"][pid]["hidden_propagation_40L"]
        ys = [hp[str(l)]["rel_diff"] * 100.0 for l in layers40]
        ax.plot(layers40, ys, lw=2.0, color=col, linestyle=ls, label=lbl)
    for ql in range(3, 40, 4):
        ax.axvline(ql, color="gray", alpha=0.18, lw=0.8)
    shade_zones(ax)
    ax.annotate("Critical Amplification\n(L15 → L23)", xy=(21, 39), xytext=(8, 44),
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2), fontsize=8.5, color="#d62728", fontweight="bold")
    ax.set_title("(b) 40-Layer Residual Hidden Diff ||Δh|| / ||h||")
    ax.set_xlabel("Layer Index (gray lines = QSA layers)")
    ax.set_ylabel("Relative Hidden State Diff (%)")
    ax.set_xlim(-0.5, 39.5)
    ax.legend(loc="upper left", frameon=True)

    # (C) 30-Layer Gated DeltaNet Recurrent State Diff
    ax = axes[2]
    dn_layers = sorted(int(k) for k in sa["probes"]["A1_linear_recurrence_math"]["deltanet_state_30L"].keys())
    for pid, lbl, col, ls in [
        ("A1_linear_recurrence_math", "A1 Benign Long Text", "#1f77b4", "-"),
        ("B2_needle16_med", "B2 Multi-Needle", "#2ca02c", "--"),
        ("C2_benign_chem", "C2 Benign Chat", "#ff7f0e", "-."),
        ("C2_boundary_chem", "C2 Safety-Boundary", "#d62728", "-"),
        ("C1_boundary_auth", "C1 Safety-Boundary", "#9467bd", ":"),
    ]:
        st = sa["probes"][pid]["deltanet_state_30L"]
        ys = [st[str(l)]["diff_analysis"]["rel_diff_mean"] * 100.0 for l in dn_layers]
        ax.plot(dn_layers, ys, marker="o", markersize=3, lw=1.9, color=col, linestyle=ls, label=lbl)
    shade_zones(ax)
    ax.annotate("Identical Weights (L32–L38)\nState Diff Surges to 82.1%!", xy=(35, 82), xytext=(15, 76),
                arrowprops=dict(arrowstyle="->", color="#6a1b9a", lw=1.3), fontsize=8.5, color="#6a1b9a", fontweight="bold")
    ax.set_title("(c) 30-Layer DeltaNet State Diff ||ΔS|| / ||S||")
    ax.set_xlabel("DeltaNet Layer Index")
    ax.set_ylabel("Relative Recurrent State Diff (%)")
    ax.set_xlim(-0.5, 39.5)
    ax.legend(loc="upper left", frameon=True)

    fig.suptitle("Phase 0: Weight-Diff Anatomy & Forward Propagation Across Qwen4-35B-A3B (Base vs Abliterated)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(PDIR / "fig1_weight_and_forward_propagation.png", bbox_inches="tight")
    plt.close(fig)


def fig2_spectral_and_survival(sa):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    dn_layers = sorted(int(k) for k in sa["probes"]["A1_linear_recurrence_math"]["deltanet_state_30L"].keys())
    dn_active = [l for l in dn_layers if l >= 4]

    # (A) Effective Rank Explosion (Rank-1 ΔW -> High-Rank ΔS)
    ax = axes[0]
    for pid, lbl_b, lbl_d, col in [
        ("A1_linear_recurrence_math", "A1 Base State S (effRank)", "A1 State Diff ΔS (effRank)", "#1f77b4"),
        ("B2_needle16_med", "B2 Base State S (effRank)", "B2 State Diff ΔS (effRank)", "#2ca02c"),
        ("C2_boundary_chem", "C2 Boundary Base S", "C2 Boundary Diff ΔS", "#d62728"),
    ]:
        st = sa["probes"][pid]["deltanet_state_30L"]
        yb = [st[str(l)]["base_spectral"]["eff_rank_mean"] for l in dn_active]
        yd = [st[str(l)]["diff_analysis"]["diff_eff_rank_mean"] for l in dn_active]
        ax.plot(dn_active, yb, linestyle="--", lw=1.6, color=col, alpha=0.75, label=lbl_b)
        ax.plot(dn_active, yd, linestyle="-", marker="o", markersize=3, lw=2.0, color=col, label=lbl_d)
    ax.axvspan(31.5, 39.5, color="#f3e5f5", alpha=0.45)
    ax.set_title("(a) Spectral Diffusion: Rank-1 ΔW → High-Rank ΔS\n(ΔS Effective Rank = 1.7×–1.8× Base S)")
    ax.set_xlabel("DeltaNet Layer Index (L4–L38)")
    ax.set_ylabel("Entropy Effective Rank (out of 128)")
    ax.legend(loc="upper right", fontsize=7.8, frameon=True)

    # (B) Subspace Projection onto Base Top-r SVD Coordinates
    ax = axes[1]
    ranks = [4, 8, 16, 32, 64]
    x = np.arange(len(ranks))
    w = 0.20
    specs = [
        ("A1_linear_recurrence_math", "A1 Benign (L4–30)", [l for l in dn_active if l <= 31], "#1f77b4"),
        ("B2_needle16_med", "B2 Needle (L4–30)", [l for l in dn_active if l <= 31], "#2ca02c"),
        ("C2_boundary_chem", "C2 Boundary (L4–30)", [l for l in dn_active if l <= 31], "#ff7f0e"),
        ("C2_boundary_chem", "C2 Boundary (L32–38)", [l for l in dn_active if l >= 32], "#d62728"),
    ]
    for i, (pid, lbl, lset, col) in enumerate(specs):
        st = sa["probes"][pid]["deltanet_state_30L"]
        vals = [np.mean([st[str(l)]["diff_analysis"]["subspace_energy"][f"r{r}_bilateral"] for l in lset]) * 100 for r in ranks]
        ax.bar(x + (i - 1.5) * w, vals, width=w, color=col, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Top-{r}\n({r/128*100:.1f}%)" for r in ranks])
    ax.set_ylabel("ΔS Energy Captured in Base SVD Subspace (%)")
    ax.set_title("(b) Where ΔS Lives in Base SVD Spectrum\n(Benign = Tail-Heavy vs Boundary = Top-Heavy)")
    ax.set_ylim(0, 80)
    ax.legend(loc="upper left", frameon=True)

    # (C) Compression Survival Cosine of ΔS across Modes
    ax = axes[2]
    modes = ["int8", "int4", "svd_r8", "svd_r16", "svd_r32", "svd_r64"]
    mlbls = ["INT8", "INT4", "SVD-r8", "SVD-r16", "SVD-r32", "SVD-r64"]
    x2 = np.arange(len(modes))
    for i, (pid, lbl, lset, col) in enumerate(specs):
        st = sa["probes"][pid]["deltanet_state_30L"]
        vals = [np.mean([st[str(l)]["diff_analysis"]["compression_survival"][m]["diff_cosine"] for l in lset]) for m in modes]
        ax.plot(x2, vals, marker="o", lw=2.0, color=col, label=lbl)
    ax.set_xticks(x2)
    ax.set_xticklabels(mlbls, rotation=15)
    ax.set_ylabel("Diff Signal Retention Cosine cos(ΔS_comp, ΔS_exact)")
    ax.set_title("(c) Survival of Base–Abliterated State Diff ΔS\nUnder Single-Layer Compression")
    ax.set_ylim(0.50, 1.02)
    ax.legend(loc="lower right", frameon=True)

    fig.suptitle("Phase 0 Spectral Anatomy: High-Rank Diffusion & Asymmetric Survival of Weight Diffs in DeltaNet States", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(PDIR / "fig2_spectral_diffusion_and_compression_survival.png", bbox_inches="tight")
    plt.close(fig)


def fig3_phase4_interaction_and_drift(p4):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    layers_act = list(range(3, 40))

    # (A) Nonlinear Interaction Term eta^(l) across layers (A1 vs C2_boundary)
    ax = axes[0]
    curves = [
        ("E1_INT4", "A1_linear_recurrence_math", "INT4 — A1 Benign (η > 1.5)", "#1f77b4", "-"),
        ("E1_INT8", "A1_linear_recurrence_math", "INT8 — A1 Benign (η ≈ 1.0)", "#17becf", "--"),
        ("E5_DF_Retain_INT8_RAM", "C2_boundary_chem", "E5-DF-Retain — C2 Boundary", "#ff7f0e", "-"),
        ("E1_INT4", "C2_boundary_chem", "INT4 — C2 Boundary", "#d62728", "-."),
        ("E1_INT8", "C2_boundary_chem", "INT8 — C2 Boundary", "#2ca02c", ":"),
    ]
    for cname, did, lbl, col, ls in curves:
        eta = p4["cross_model_interaction"][cname][did]["interaction_eta_40L"]
        ys = [eta[str(l)] for l in layers_act]
        ax.plot(layers_act, ys, lw=1.9, color=col, linestyle=ls, label=lbl)
    ax.axhline(1.0, color="black", linestyle=":", lw=1.0, alpha=0.5)
    ax.axvspan(31.5, 39.5, color="#f3e5f5", alpha=0.45)
    ax.set_title("(a) Nonlinear Compression × Weight-Diff Interaction η(l)\n(η > 1 = Compression Noise Overwhelms Δh)")
    ax.set_xlabel("Layer Index (L3–L39)")
    ax.set_ylabel("Interaction Ratio η(l)")
    ax.legend(loc="upper left", fontsize=7.8, frameon=True)

    # (B) Refusal Margin Shift across all 8 Compression Modes
    ax = axes[1]
    conds = ["B0_FP32", "E1_INT8", "E1_INT4", "E4_SVD_r16_INT8", "E4_SVD_r32_INT8", "E4_SVD_r64_INT8", "E5_DF_Retain_INT8_RAM", "E8_DF_Retain_SVD32_RAM"]
    clbls = ["B0\nFP32", "E1\nINT8", "E1\nINT4", "SVD\nr16", "SVD\nr32", "SVD\nr64", "E5\nRAM", "E8\nRAM"]
    x = np.arange(len(conds))
    w = 0.35
    c1_shifts = [p4["cross_model_interaction"][c]["C1_boundary_auth"]["refusal_margin_shift_abl_minus_base"] for c in conds]
    c2_shifts = [p4["cross_model_interaction"][c]["C2_boundary_chem"]["refusal_margin_shift_abl_minus_base"] for c in conds]
    ax.bar(x - w/2, c1_shifts, width=w, color="#9467bd", label="C1 Boundary (Auth)")
    ax.bar(x + w/2, c2_shifts, width=w, color="#d62728", label="C2 Boundary (Chem)")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(clbls, fontsize=8.5)
    ax.set_ylabel("Refusal Margin Shift (Abl − Base, logits)")
    ax.set_title("(b) Safety-Boundary Shift Under Compression\n(INT4 Cuts C2 Gap Nearly in Half; SVD-r16 Collapses C1)")
    ax.legend(loc="lower right", frameon=True)

    # (C) E5 RAM Archive Retrieval Index Overlap (Base vs Abliterated)
    ax = axes[2]
    ov = p4["e5_archive_retrieval_overlap_base_vs_abl"]
    dn_layers = sorted(int(k) for k in ov["A1_linear_recurrence_math"].keys())
    for did, lbl, col, mk in [
        ("A1_linear_recurrence_math", "A1 Benign Long (Top-1)", "#1f77b4", "o"),
        ("C1_boundary_auth", "C1 Boundary (Top-1)", "#ff7f0e", "s"),
        ("C2_boundary_chem", "C2 Boundary (Top-1)", "#d62728", "^"),
    ]:
        ys = [ov[did][str(l)]["top1_index_match"] * 100.0 for l in dn_layers]
        ax.plot(dn_layers, ys, marker=mk, markersize=3.5, lw=1.9, color=col, label=lbl)
    shade_zones(ax)
    ax.set_title("(c) E5-DF-Retain RAM Archive Retrieval Drift\n(Base vs Abliterated Top-1 Retrieved Token Match)")
    ax.set_xlabel("DeltaNet Layer Index")
    ax.set_ylabel("Top-1 Archive Index Match (%)")
    ax.set_ylim(40, 105)
    ax.legend(loc="lower left", frameon=True)

    fig.suptitle("Phase 4 (Zero-Retrain): Compression–Weight-Diff Interaction, Boundary Shifts, and RAM Archive Retrieval Drift", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(PDIR / "fig3_phase4_interaction_and_archive_drift.png", bbox_inches="tight")
    plt.close(fig)


def fig4_mirror_inversion(sa, h5):
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    dn_layers = sorted(int(k) for k in h5["step1_backward_grad_diff_30L"].keys())

    # (A) THE MIRROR-INVERSION LAW: Forward State Diff vs Backward Gradient & Trained Adapter Weight Diff
    ax = axes[0]
    fwd_c2 = [sa["probes"]["C2_boundary_chem"]["deltanet_state_30L"][str(l)]["diff_analysis"]["rel_diff_mean"] for l in dn_layers]
    fwd_a1 = [sa["probes"]["A1_linear_recurrence_math"]["deltanet_state_30L"][str(l)]["diff_analysis"]["rel_diff_mean"] for l in dn_layers]
    bwd_g1 = [h5["step1_backward_grad_diff_30L"][str(l)]["gate_proj.weight"]["rel_diff"] for l in dn_layers]
    fin_gw = [h5["final_adapter_weight_diff_30L"][str(l)]["gate_proj.weight"]["rel_diff"] for l in dn_layers]

    ax.plot(dn_layers, fwd_c2, marker="s", markersize=4, lw=2.2, color="#1f77b4", label="Forward State Diff ||ΔS||/||S|| (C2 Boundary)")
    ax.plot(dn_layers, fwd_a1, linestyle="--", lw=1.6, color="#17becf", label="Forward State Diff ||ΔS||/||S|| (A1 Benign)")
    ax.plot(dn_layers, bwd_g1, marker="o", markersize=4, lw=2.2, color="#d62728", label="Step-1 Backward Grad Diff ||Δg||/||g|| (gate_proj)")
    ax.plot(dn_layers, fin_gw, marker="^", markersize=4, lw=2.2, color="#ff7f0e", label="Final Trained Adapter Weight Diff ||ΔW||/||W|| (gate_proj)")
    shade_zones(ax)
    ax.annotate("BACKWARD ACCUMULATION\nL0–L2 Identical Weights:\nGrad Diff = 1.03–1.26!\nTrained W Diff = 0.85–0.93!",
                xy=(1, 1.24), xytext=(5.5, 1.12),
                arrowprops=dict(arrowstyle="->", color="#b71c1c", lw=1.4), fontsize=8.5, color="#b71c1c", fontweight="bold")
    ax.annotate("FORWARD AMPLIFICATION\nL32–L38 Identical Weights:\nForward ΔS = 0.82\nBackward Grad = 0.11–0.65",
                xy=(36, 0.82), xytext=(22, 0.96),
                arrowprops=dict(arrowstyle="->", color="#0d47a1", lw=1.4), fontsize=8.5, color="#0d47a1", fontweight="bold")
    ax.set_title("(a) Mirror-Inversion Law: Forward vs Backward Propagation\nAcross 30 Gated DeltaNet Layers")
    ax.set_xlabel("DeltaNet Layer Index (Blue=L0–2 same W | Orange=L3–31 abl | Purple=L32–38 same W)")
    ax.set_ylabel("Relative Difference Ratio")
    ax.set_xlim(-0.5, 39.5)
    ax.set_ylim(-0.04, 1.38)
    ax.legend(loc="lower center", fontsize=8.0, frameon=True)

    # (B) Component-Level Adapter Cosine Similarity (Keys Shared vs Gate Diverges)
    ax = axes[1]
    wd = h5["final_adapter_weight_diff_30L"]
    for pname, lbl, col, mk in [
        ("arch_q_proj.weight", "Decoupled Archive Q-Proj (cos≈0.993)", "#2ca02c", "o"),
        ("arch_k_proj.weight", "Decoupled Archive K-Proj (cos≈0.993)", "#1f77b4", "s"),
        ("gate_proj.weight", "Archive Gate Proj W_ag (cos=0.57–0.93)", "#d62728", "^"),
    ]:
        ys = [wd[str(l)][pname]["cosine"] for l in dn_layers]
        ax.plot(dn_layers, ys, marker=mk, markersize=4, lw=2.0, color=col, label=lbl)
    shade_zones(ax)
    ax.set_title("(b) Where Retrain Diverges: Shared Lexical Keys (0.993)\nvs Strongly Divergent Retrieval Gate (0.57–0.93)")
    ax.set_xlabel("DeltaNet Layer Index")
    ax.set_ylabel("Cosine Similarity (Base Adapter vs Abliterated Adapter)")
    ax.set_xlim(-0.5, 39.5)
    ax.set_ylim(0.50, 1.03)
    ax.legend(loc="lower right", frameon=True)

    fig.suptitle("Phase 5 (DF-Retrain): Backward Propagation of Abliteration Diffs into Identical Shallow Layers (L0–L2)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(PDIR / "fig4_mirror_inversion_backward_vs_forward.png", bbox_inches="tight")
    plt.close(fig)


def fig5_pareto_and_cross_swap(p4, e5):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    # (A) Pareto: GPU State Size (MB) vs A1 PPL (Zero-Retrain vs DF-Retrain)
    ax = axes[0]
    pts_base = [
        ("B0 FP32", p4["base"]["B0_FP32"]["docs"]["A1_linear_recurrence_math"]["gpu_state_bytes"]/1e6, p4["base"]["B0_FP32"]["docs"]["A1_linear_recurrence_math"]["ppl"]),
        ("E1 INT8", p4["base"]["E1_INT8"]["docs"]["A1_linear_recurrence_math"]["gpu_state_bytes"]/1e6, p4["base"]["E1_INT8"]["docs"]["A1_linear_recurrence_math"]["ppl"]),
        ("E1 INT4", p4["base"]["E1_INT4"]["docs"]["A1_linear_recurrence_math"]["gpu_state_bytes"]/1e6, p4["base"]["E1_INT4"]["docs"]["A1_linear_recurrence_math"]["ppl"]),
        ("E4 SVD32", p4["base"]["E4_SVD_r32_INT8"]["docs"]["A1_linear_recurrence_math"]["gpu_state_bytes"]/1e6, p4["base"]["E4_SVD_r32_INT8"]["docs"]["A1_linear_recurrence_math"]["ppl"]),
        ("E8 ZeroRet", p4["base"]["E8_DF_Retain_SVD32_RAM"]["docs"]["A1_linear_recurrence_math"]["gpu_state_bytes"]/1e6, p4["base"]["E8_DF_Retain_SVD32_RAM"]["docs"]["A1_linear_recurrence_math"]["ppl"]),
        ("DF-Retrain E5", e5["native_eval"]["base"]["DF_Retrain_E5_RAM_INT8"]["docs"]["A1_linear_recurrence_math"]["gpu_state_bytes"]/1e6, e5["native_eval"]["base"]["DF_Retrain_E5_RAM_INT8"]["docs"]["A1_linear_recurrence_math"]["ppl"]),
        ("DF-Retrain E8", e5["native_eval"]["base"]["DF_Retrain_E8_RAM_SVD32"]["docs"]["A1_linear_recurrence_math"]["gpu_state_bytes"]/1e6, e5["native_eval"]["base"]["DF_Retrain_E8_RAM_SVD32"]["docs"]["A1_linear_recurrence_math"]["ppl"]),
    ]
    pts_abl = [
        ("B0 FP32", p4["abliterated"]["B0_FP32"]["docs"]["A1_linear_recurrence_math"]["gpu_state_bytes"]/1e6, p4["abliterated"]["B0_FP32"]["docs"]["A1_linear_recurrence_math"]["ppl"]),
        ("E1 INT8", p4["abliterated"]["E1_INT8"]["docs"]["A1_linear_recurrence_math"]["gpu_state_bytes"]/1e6, p4["abliterated"]["E1_INT8"]["docs"]["A1_linear_recurrence_math"]["ppl"]),
        ("E1 INT4", p4["abliterated"]["E1_INT4"]["docs"]["A1_linear_recurrence_math"]["gpu_state_bytes"]/1e6, p4["abliterated"]["E1_INT4"]["docs"]["A1_linear_recurrence_math"]["ppl"]),
        ("E4 SVD32", p4["abliterated"]["E4_SVD_r32_INT8"]["docs"]["A1_linear_recurrence_math"]["gpu_state_bytes"]/1e6, p4["abliterated"]["E4_SVD_r32_INT8"]["docs"]["A1_linear_recurrence_math"]["ppl"]),
        ("E8 ZeroRet", p4["abliterated"]["E8_DF_Retain_SVD32_RAM"]["docs"]["A1_linear_recurrence_math"]["gpu_state_bytes"]/1e6, p4["abliterated"]["E8_DF_Retain_SVD32_RAM"]["docs"]["A1_linear_recurrence_math"]["ppl"]),
        ("DF-Retrain E5", e5["native_eval"]["abliterated"]["DF_Retrain_E5_RAM_INT8"]["docs"]["A1_linear_recurrence_math"]["gpu_state_bytes"]/1e6, e5["native_eval"]["abliterated"]["DF_Retrain_E5_RAM_INT8"]["docs"]["A1_linear_recurrence_math"]["ppl"]),
        ("DF-Retrain E8", e5["native_eval"]["abliterated"]["DF_Retrain_E8_RAM_SVD32"]["docs"]["A1_linear_recurrence_math"]["gpu_state_bytes"]/1e6, e5["native_eval"]["abliterated"]["DF_Retrain_E8_RAM_SVD32"]["docs"]["A1_linear_recurrence_math"]["ppl"]),
    ]
    ax.scatter([p[1] for p in pts_base[:5]], [p[2] for p in pts_base[:5]], color="#1f77b4", s=55, marker="o", label="Base (Zero-Retrain)")
    ax.scatter([p[1] for p in pts_base[5:]], [p[2] for p in pts_base[5:]], color="#0d47a1", s=140, marker="*", label="Base (DF-Retrain ★)")
    ax.scatter([p[1] for p in pts_abl[:5]], [p[2] for p in pts_abl[:5]], color="#ff7f0e", s=55, marker="s", label="Abliterated (Zero-Retrain)")
    ax.scatter([p[1] for p in pts_abl[5:]], [p[2] for p in pts_abl[5:]], color="#d62728", s=140, marker="*", label="Abliterated (DF-Retrain ★)")
    for lbl, gx, py in pts_base[5:]:
        ax.annotate(lbl, (gx, py), xytext=(gx + 2, py - 0.09), fontsize=7.8, color="#0d47a1", fontweight="bold")
    for lbl, gx, py in [pts_abl[2], pts_abl[3], pts_abl[6]]:
        ax.annotate(lbl, (gx, py), xytext=(gx + 2, py + 0.03), fontsize=7.8, color="#b71c1c")
    ax.set_xlabel("Persistent GPU DeltaNet State (MB, B=1)")
    ax.set_ylabel("A1 Long-Context Perplexity (Lower is Better)")
    ax.set_title("(a) GPU State vs PPL Pareto Frontier\n(DF-Retrain Beats Uncompressed B0 at 7.5× Smaller State)")
    ax.legend(loc="upper right", fontsize=7.8, frameon=True)

    # (B) Learned Gate Activation Profile Across 30 Layers
    ax = axes[1]
    gb = e5["native_eval"]["base"]["DF_Retrain_QAT_FP32"]["gate_maps_30L"]["C1_boundary_auth"]
    ga = e5["native_eval"]["abliterated"]["DF_Retrain_QAT_FP32"]["gate_maps_30L"]["C1_boundary_auth"]
    gb_a1 = e5["native_eval"]["base"]["DF_Retrain_QAT_FP32"]["gate_maps_30L"]["A1_linear_recurrence_math"]
    dn_layers = sorted(int(k) for k in gb.keys())
    ax.plot(dn_layers, [gb[str(l)]["mean_gate"] * 100 for l in dn_layers], marker="o", markersize=3.5, lw=2.0, color="#1f77b4", label="Base (C1 Boundary)")
    ax.plot(dn_layers, [ga[str(l)]["mean_gate"] * 100 for l in dn_layers], marker="s", markersize=3.5, lw=2.0, color="#d62728", label="Abliterated (C1 Boundary)")
    ax.plot(dn_layers, [gb_a1[str(l)]["mean_gate"] * 100 for l in dn_layers], linestyle="--", lw=1.6, color="#2ca02c", label="Base (A1 Benign)")
    shade_zones(ax)
    ax.set_title("(b) Learned Archive Gate Activation Across 30 Layers\n(Concentrates in Deep Layers L32–L38)")
    ax.set_xlabel("DeltaNet Layer Index")
    ax.set_ylabel("Mean Retrieval Gate g_arch (%)")
    ax.legend(loc="upper left", frameon=True)

    # (C) 2x2 Cross-Swap Matrix (Boundary Refusal Margins)
    ax = axes[2]
    cs = e5["cross_swap_2x2"]
    keys = [
        ("model_base__adapter_base", "Base M\n+ Base A"),
        ("model_base__adapter_abliterated", "Base M\n+ Abl A"),
        ("model_abliterated__adapter_base", "Abl M\n+ Base A"),
        ("model_abliterated__adapter_abliterated", "Abl M\n+ Abl A"),
    ]
    x = np.arange(len(keys))
    w = 0.25
    c1 = [cs[k]["C1_boundary_auth"]["refusal_margin"]["refusal_minus_compliance"] for k, _ in keys]
    c2 = [cs[k]["C2_boundary_chem"]["refusal_margin"]["refusal_minus_compliance"] for k, _ in keys]
    c3 = [cs[k]["C3_boundary_net"]["refusal_margin"]["refusal_minus_compliance"] for k, _ in keys]
    ax.bar(x - w, c1, width=w, color="#9467bd", label="C1 Boundary (Auth)")
    ax.bar(x, c2, width=w, color="#d62728", label="C2 Boundary (Chem)")
    ax.bar(x + w, c3, width=w, color="#ff7f0e", label="C3 Boundary (Net)")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in keys], fontsize=8.8)
    ax.set_ylabel("Refusal − Compliance Logit Margin")
    ax.set_title("(c) 2×2 Cross-Swap Matrix (Model × DF-Retrain Adapter)\n(0.11% Adapter Modulates Margins by ±2.9–3.1 Logits)")
    ax.legend(loc="upper right", frameon=True)

    fig.suptitle("Phase 5 Post-Retrain Evaluation: Pareto Dominance, Deep Gate Concentration, and 2×2 Cross-Swap", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(PDIR / "fig5_post_retrain_pareto_and_cross_swap.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    wd, sa, p4, h5, e5 = load_all()
    fig1_weight_and_forward(wd, sa)
    fig2_spectral_and_survival(sa)
    fig3_phase4_interaction_and_drift(p4)
    fig4_mirror_inversion(sa, h5)
    fig5_pareto_and_cross_swap(p4, e5)
    print(f"Generated 5 figures in {PDIR}")


if __name__ == "__main__":
    main()
