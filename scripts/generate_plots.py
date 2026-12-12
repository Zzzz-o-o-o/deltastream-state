"""Generate publication-quality charts and Pareto frontier plots from experiment results."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def setup_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#fafafa",
        "axes.grid": True,
        "grid.alpha": 0.35,
        "grid.linestyle": "--",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
    })


def plot_phase0_anatomy() -> None:
    p0_path = RESULTS_DIR / "phase0_anatomy.json"
    if not p0_path.exists():
        return
    data = json.loads(p0_path.read_text(encoding="utf-8"))
    scales = data["scale_vram_breakdown"]
    dyn = data["state_dynamics"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))

    # Left: M_weights vs M_state vs TF KV@128k (log scale)
    ax = axes[0]
    labels = [r["scale"] for r in scales]
    x = np.arange(len(labels))
    w_mb = [r["M_weights_bytes"] / 1e6 for r in scales]
    st_mb = [r["M_state_total_bytes"] / 1e6 for r in scales]
    tf_mb = [r["TF_MHA_KV_128k_bytes"] / 1e6 for r in scales]

    width = 0.26
    ax.bar(x - width, st_mb, width, label="DeltaStream O(1) State (All T)", color="#2563eb")
    ax.bar(x, w_mb, width, label="Model Weights (BF16)", color="#64748b")
    ax.bar(x + width, tf_mb, width, label="Matched TF MHA KV @ 128k", color="#dc2626")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=12, ha="right")
    ax.set_ylabel("Memory (MB, Log Scale)")
    ax.set_title("Phase 0: State vs Weights vs Transformer KV@128k")
    ax.legend()
    for i, r in enumerate(scales):
        ax.text(
            i - width,
            st_mb[i] * 1.25,
            f"{r['state_share_of_peak_pct']:.2f}%\nof Peak",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#1d4ed8",
            fontweight="bold",
        )

    # Right: Redundancy spectrum per layer tensor (SVD@50%, PCA@50%, DCT@50%, RelDelta)
    ax = axes[1]
    tkeys = list(dyn.keys())
    y_pos = np.arange(len(tkeys))
    svd50 = [dyn[k]["svd_energy_50pct_rank"] * 100 for k in tkeys]
    pca50 = [dyn[k]["pca_energy_50pct_dim"] * 100 for k in tkeys]
    dct50 = [dyn[k]["dct_energy_50pct"] * 100 for k in tkeys]
    h = 0.25
    ax.barh(y_pos - h, svd50, h, label="SVD Energy @ 50% Rank", color="#0f766e")
    ax.barh(y_pos, pca50, h, label="PCA Energy @ 50% Dim", color="#7c3aed")
    ax.barh(y_pos + h, dct50, h, label="DCT Energy @ 50% Freq", color="#ea580c")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(tkeys)
    ax.set_xlabel("Captured Energy (%)")
    ax.set_xlim(0, 108)
    ax.set_title("Phase 0: Spatial & Spectral Energy Concentration by Tier")
    ax.legend(loc="lower right")

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "fig1_phase0_anatomy.png", dpi=160)
    plt.close(fig)


def plot_phase2_3_pareto() -> None:
    p_path = RESULTS_DIR / "phase1_2_3_summary.json"
    if not p_path.exists():
        return
    data = json.loads(p_path.read_text(encoding="utf-8"))
    rows = [r for r in data["rows"] if r["phase"] in ("Baseline", "Phase2_Lossy", "Phase3_Combined")]

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.5))

    family_colors = {
        "B0": "#111827",
        "E1": "#2563eb",
        "E2": "#ea580c",
        "E3": "#7c3aed",
        "E4": "#059669",
        "E5": "#dc2626",
        "E6": "#0891b2",
        "E7": "#ca8a04",
        "E8": "#be185d",
    }

    # Left: Pareto Frontier — Compression Ratio vs KL Divergence (log scale)
    ax = axes[0]
    left_offsets = {
        "B0": (6, 2),
        "E1-INT8": (6, 2),
        "E1-INT4": (6, -8),
        "E1-BlockMixed": (-58, -14),
        "E4-TierAware-DF_AV": (6, 5),
        "E2-PCA-r50-INT8": (6, 4),
        "E2-DCT-r50-INT8": (6, 2),
        "E3-EMA-INT4-EF": (6, -10),
        "E4-LR25-INT8": (6, 3),
        "E5-Compress-INT4+RAM": (6, 3),
        "E7-LR35-Sp5-INT8": (6, 4),
        "E8-Compress-RAM": (6, 3),
    }
    for r in rows:
        fam = r["method"].split("-")[0]
        c = family_colors.get(fam, "#555555")
        kld = max(r["kl_divergence"], 1e-6)
        ax.scatter(r["compression_ratio"], kld, color=c, s=68, alpha=0.88, edgecolors="white", linewidth=0.7)
        if r["method"] in left_offsets:
            ax.annotate(
                r["method"],
                (r["compression_ratio"], kld),
                textcoords="offset points",
                xytext=left_offsets[r["method"]],
                fontsize=7.3,
            )
    ax.set_yscale("log")
    ax.set_xlim(0.6, 3.18)
    ax.set_xlabel("State Compression Ratio (x, Higher = Smaller GPU State)")
    ax.set_ylabel("KL Divergence D_KL(P_base || P_comp) (Lower = Better)")
    ax.set_title("Phase 2-3 Pareto Frontier: State Compression vs Quality (KLD)")
    for fam, col in family_colors.items():
        ax.scatter([], [], color=col, label=fam, s=50)
    ax.legend(ncol=3, loc="upper left")

    # Right: Decode Speed (tok/s) vs Top-1 Agreement (%)
    ax = axes[1]
    right_offsets = {
        "B0": (-16, -13),
        "E1-INT8": (6, -12),
        "E1-INT4": (6, -4),
        "E1-BlockMixed": (6, -4),
        "E2-PCA-r50-INT8": (5, -4),
        "E3-EMA-INT4-EF": (6, -3),
        "E4-LR25-Sp5-INT8": (6, -4),
        "E4-TierAware-DF_AV": (6, 3),
        "E5-Compress-INT4+RAM": (-65, -13),
        "E7-LR35-Sp5-INT8": (5, -11),
        "E8-Compress-RAM": (6, -3),
    }
    for r in rows:
        fam = r["method"].split("-")[0]
        c = family_colors.get(fam, "#555555")
        ax.scatter(
            r["decode_tps"],
            r["top1_agreement"] * 100.0,
            color=c,
            s=max(35, min(200, r["compression_ratio"] * 40)),
            alpha=0.85,
            edgecolors="white",
            linewidth=0.7,
        )
        if r["method"] in right_offsets:
            ax.annotate(
                r["method"],
                (r["decode_tps"], r["top1_agreement"] * 100.0),
                textcoords="offset points",
                xytext=right_offsets[r["method"]],
                fontsize=7.3,
            )
    ax.set_xlabel("Decode Throughput (tok/s, Higher = Faster)")
    ax.set_ylabel("Top-1 Token Agreement vs B0 (%)")
    ax.set_ylim(55, 105)
    ax.set_title("Phase 2-3 Speed vs Inference Quality (Size ~ CR)")

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "fig2_phase2_3_pareto.png", dpi=160)
    plt.close(fig)


def plot_phase4_saturation_and_retention() -> None:
    p4_path = RESULTS_DIR / "phase4_longctx_results.json"
    if not p4_path.exists():
        return
    data = json.loads(p4_path.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2))

    # Left: 4A End-to-End Trained MQAR Saturation Curve (kv = 16 -> 128)
    ax = axes[0]
    mqar_rows = data["mqar_saturation"]
    df_arch_path = RESULTS_DIR / "phase4_df_archive_results.json"
    df_arch_rows = json.loads(df_arch_path.read_text(encoding="utf-8"))["mqar_df_archive"] if df_arch_path.exists() else []
    combined_mqar = mqar_rows + df_arch_rows

    kv_conds = ["kv16_d32", "kv32_d32", "kv48_d64", "kv64_d64", "kv96_d64", "kv128_d64"]
    kv_nums = [16, 32, 48, 64, 96, 128]
    plot_methods = [
        ("T0_RoPE_TF", "T0: RoPE Transformer (O(T) KV)", "#111827", "-o", 2.2),
        ("B0_DS_3Tier", "B0: DeltaStream 3-Tier (Fixed O(1))", "#2563eb", "-s", 2.2),
        ("E1_INT8", "E1-INT8: Compressed State (1.55x)", "#0891b2", "--^", 1.7),
        ("E1_INT4", "E1-INT4: Compressed State (2.19x)", "#f97316", ":v", 1.8),
        ("E4_LR35_Sp5", "E4: Low-Rank+Sparse (All Tiers)", "#a16207", ":x", 1.6),
        ("E5_Retain_O1GPU", "E5-AV-Retain (AV-only Archive, O(1) GPU)", "#9ca3af", "--d", 1.5),
        ("E5_DF_Retain_O1GPU", "E5-DF-Retain (DeltaFlow RAM Archive, O(1) GPU)", "#dc2626", "-P", 2.6),
        ("E8_DF_Retain_O1GPU", "E8-DF-Retain (TierAware LR+INT8+RAM, O(1) GPU)", "#9333ea", "--*", 2.1),
    ]
    for mid, lab, col, style, lw in plot_methods:
        ys = []
        for cname in kv_conds:
            match = [r["accuracy"] * 100.0 for r in combined_mqar if r["condition"] == cname and r["method"] == mid]
            ys.append(match[0] if match else np.nan)
        ax.plot(kv_nums, ys, style, color=col, label=lab, linewidth=lw, markersize=6)

    ax.axvline(32, color="#64748b", linestyle=":", linewidth=1.2)
    ax.text(33.5, 5, "Train Limit\n(kv=32, N_s=32)", fontsize=8, color="#475569")
    ax.set_xlabel("Number of Key-Value Pairs (kv)")
    ax.set_ylabel("Associative Recall Accuracy (%)")
    ax.set_ylim(0, 106)
    ax.set_title("4A. End-to-End Trained MQAR Saturation & Hierarchical Recovery")
    ax.legend(loc="center right", fontsize=7.2)

    # Right: 4B Isolated Multi-Needle Oversaturation (N=16..512 > N_s=64, T=1k..32k)
    ax = axes[1]
    mn_rows = data["multineedle_oversaturation"]
    x_labels = []
    seen = set()
    for r in mn_rows:
        k = (r["n_needles"], r["context_length"])
        if k not in seen:
            seen.add(k)
            x_labels.append(k)
    xs = np.arange(len(x_labels))
    mn_specs = [
        ("T0_Exact_KV", "T0: Exact Transformer KV (O(T) VRAM)", "#111827", "-o", 2.4),
        ("B0_Linear_DeltaFlow", "B0: Linear DeltaFlow (alpha=0.999)", "#93c5fd", "--^", 1.8),
        ("B0_AnchorVault_64", "B0: Original AnchorVault (N_s=64)", "#2563eb", "-s", 2.2),
        ("Exp_AV_256_INT4", "Expanded AV (N_s=256 INT4, Same GPU VRAM)", "#059669", "-.d", 2.1),
        ("E5_Hierarchical_RAM", "E5: Hierarchical Archive (O(1) GPU + RAM)", "#dc2626", "-P", 2.4),
    ]
    for mid, lab, col, style, lw in mn_specs:
        ys = []
        for n_nd, t_len in x_labels:
            m = [r["top1_recall"] * 100.0 for r in mn_rows if r["n_needles"] == n_nd and r["context_length"] == t_len and r["method"] == mid]
            ys.append(m[0] if m else np.nan)
        ax.plot(xs, ys, style, color=col, label=lab, linewidth=lw, markersize=6)

    ax.set_xticks(xs)
    ax.set_xticklabels([f"N={n}\nT={t//1024}k" for n, t in x_labels])
    ax.set_ylabel("Needle Top-1 Recall (%)")
    ax.set_ylim(0, 106)
    ax.set_title("4B. Multi-Needle Oversaturation (N > N_s=64, T=1k..32k)")
    ax.legend(loc="lower left", fontsize=7.8)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "fig3_saturation_and_retention.png", dpi=160)
    plt.close(fig)


def plot_phase4_drift_and_scaling() -> None:
    p4_path = RESULTS_DIR / "phase4_longctx_results.json"
    if not p4_path.exists():
        return
    data = json.loads(p4_path.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2))

    # Left: 4C State Drift over 4096 Real English Bytes
    ax = axes[0]
    drift = data["long_context_drift"]
    methods = sorted(set(r["method"] for r in drift))
    cmap = plt.cm.tab10(np.linspace(0, 1, max(10, len(methods))))
    for idx, m in enumerate(methods):
        sub = sorted([r for r in drift if r["method"] == m], key=lambda z: z["step"])
        ax.plot(
            [r["step"] for r in sub],
            [max(r["kl_divergence"], 1e-6) for r in sub],
            "-o",
            label=m,
            color=cmap[idx],
            linewidth=1.8,
            markersize=5,
        )
    ax.set_yscale("log")
    ax.set_xlabel("Context Length (Tokens / Bytes)")
    ax.set_ylabel("KL Divergence vs B0 (Log Scale)")
    ax.set_title("4C. Long-Context State Drift Trajectory (Real Text, T=256..4096)")
    ax.legend(ncol=2, fontsize=7.5)

    # Right: 4D Real RTX 4060 8GB Peak VRAM Scaling (128M, T=1k..128k)
    ax = axes[1]
    scaling = [r for r in data["gpu_scaling_1k_to_128k"] if r["scale"] == "128M_16L"]
    s_specs = [
        ("TF_MHA", "128M Transformer MHA (O(T) KV)", "#dc2626", "-o"),
        ("TF_GQA", "128M Transformer GQA (O(T) KV)", "#f97316", "--s"),
        ("DS_B0_BF16", "128M DeltaStream B0 (O(1) BF16)", "#2563eb", "-^"),
        ("DS_E1_INT4", "128M DeltaStream E1-INT4 (O(1))", "#059669", "-.d"),
        ("DS_E5_Retain_O1GPU", "128M DeltaStream E5-Retain (O(1) GPU)", "#7c3aed", ":P"),
    ]
    for mid, lab, col, style in s_specs:
        sub = sorted([r for r in scaling if r["model"] == mid], key=lambda z: z["context_length"])
        xs = [r["context_length"] for r in sub if not r["oom"]]
        ys = [r["peak_vram_mb"] for r in sub if not r["oom"]]
        ax.plot(xs, ys, style, color=col, label=lab, linewidth=2.1, markersize=6)
        for r in sub:
            if r["oom"]:
                ax.scatter([r["context_length"]], [8188], marker="x", color=col, s=110, linewidths=2.5)
                ax.annotate("OOM\n(>8GB)", (r["context_length"], 7600), ha="center", fontsize=7.5, color=col, fontweight="bold")

    ax.axhline(8188, color="#991b1b", linestyle="--", linewidth=1.2, label="RTX 4060 Physical VRAM (8188 MB)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Context Length T (Tokens, Log2 Scale)")
    ax.set_ylabel("Peak GPU VRAM Allocated (MB, Log Scale)")
    ax.set_title("4D. Measured RTX 4060 8GB Peak VRAM (128M, T=1k..128k)")
    ax.legend(loc="upper left", fontsize=7.5)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "fig4_drift_and_vram_scaling.png", dpi=160)
    plt.close(fig)


def main() -> None:
    setup_style()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_phase0_anatomy()
    plot_phase2_3_pareto()
    plot_phase4_saturation_and_retention()
    plot_phase4_drift_and_scaling()
    print(f"Generated plots in {PLOTS_DIR}")


if __name__ == "__main__":
    main()
