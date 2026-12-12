"""Generate 4-panel publication-quality figure for Archive Retrieval Gate Co-Training on Natural Language LM."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    res_path = RESULTS_DIR / "cotrain_lm_results.json"
    if not res_path.exists():
        raise FileNotFoundError(res_path)
    data = json.loads(res_path.read_text(encoding="utf-8"))

    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#fafafa",
        "axes.grid": True,
        "grid.alpha": 0.35,
        "grid.linestyle": "--",
        "font.size": 9.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
    })

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 10.2))

    # ------------------------------------------------------------------
    # Panel A: Scratch Co-Training Learning Curve at T=256 (vs T0_LM & B0_DS_LM)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    import torch
    ckpt_dir = RESULTS_DIR / "checkpoints"
    tf_hist = torch.load(ckpt_dir / "T0_LM.pt", map_location="cpu", weights_only=False)["history"]
    b0_hist = torch.load(ckpt_dir / "DS_LM_3tier.pt", map_location="cpu", weights_only=False)["history"]
    co_hist = data["suite_a_t256"]["DS_LM_ArchCoTrain_T256"]["history"]
    ad_hist = data["suite_a_t256"]["DS_LM_ArchAdapter_300st"]["history"]

    ax.plot(
        [h["step"] for h in tf_hist if h["step"] >= 200],
        [h["val_bpc"] for h in tf_hist if h["step"] >= 200],
        "-o", color="#111827", linewidth=2.2, markersize=5.5, label="T0: RoPE Transformer (O(T) KV)",
    )
    ax.plot(
        [h["step"] for h in b0_hist if h["step"] >= 200],
        [h["val_bpc"] for h in b0_hist if h["step"] >= 200],
        "--s", color="#2563eb", linewidth=2.0, markersize=5.5, label="B0: Original DeltaStream (O(1))",
    )
    ax.plot(
        [h["step"] for h in co_hist if h["step"] >= 200],
        [h["val_bpc"] for h in co_hist if h["step"] >= 200],
        "-^", color="#ea580c", linewidth=2.1, markersize=5.5, label="Co-Trained Shared-QK DS (3.309M)",
    )
    if "DS_LM_DecoupledCoTrain_T256" in data["suite_a_t256"]:
        dec_hist = data["suite_a_t256"]["DS_LM_DecoupledCoTrain_T256"]["history"]
        ax.plot(
            [h["step"] for h in dec_hist if h["step"] >= 200],
            [h["val_bpc"] for h in dec_hist if h["step"] >= 200],
            "-P", color="#dc2626", linewidth=2.5, markersize=6.5, label="Co-Trained Decoupled-QK DS (3.295M)",
        )
    # Plot 300-step adapter shifted to start from step 1200 -> 1500
    ax.plot(
        [1200 + h["step"] for h in ad_hist],
        [h["val_bpc"] for h in ad_hist],
        "-.d", color="#059669", linewidth=1.9, markersize=5.0, label="300-Step Co-Adapter (from B0@1200)",
    )
    ax.set_xlabel("Training Steps (T = 256 Real English Bytes)")
    ax.set_ylabel("Held-Out Validation BPC (Lower = Better)")
    ax.set_title("A. Convergence Comparison (T = 256, ~3.3M Params)")
    ax.legend(loc="upper right")

    # ------------------------------------------------------------------
    # Panel B: Multi-Length Held-Out BPC Scaling (T = 256 -> 2048)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    len_bpc = data["suite_b_multilength_scaling"]["length_bpc"]
    lengths = [256, 512, 1024, 2048]
    b_specs = [
        ("PostHoc_E5_DF", "Post-Hoc E5-DF (Zero Retraining)", "#9ca3af", ":x", 1.8),
        ("B0_DS_3Tier (T=512)", "B0: DeltaStream 3-Tier (T=512)", "#2563eb", "--s", 2.1),
        ("T0_RoPE_TF (T=512)", "T0: RoPE Transformer (T=512)", "#111827", "-o", 2.2),
        ("DS_ArchCoTrain (T=512)", "DS + Shared-QK Co-Trained (T=512)", "#ea580c", "-^", 2.1),
        ("DS_DecoupledCoTrain (T=512)", "DS + Decoupled-QK Co-Trained (T=512)", "#dc2626", "-P", 2.5),
    ]
    for key, lab, col, style, lw in b_specs:
        if key not in len_bpc:
            continue
        ys = [len_bpc[key][str(L)] for L in lengths]
        ax.plot(lengths, ys, style, color=col, label=lab, linewidth=lw, markersize=6)
    ax.set_xscale("log", base=2)
    ax.set_xticks(lengths)
    ax.set_xticklabels([str(L) for L in lengths])
    ax.set_xlabel("Evaluation Context Length T (Bytes)")
    ax.set_ylabel("Contiguous Held-Out BPC (Lower = Better)")
    ax.set_title("B. Context-Length Generalization (T = 256 .. 2048)")
    ax.legend(loc="best")

    # ------------------------------------------------------------------
    # Panel C: Position-Bucketed BPC at T = 2048
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    buckets = data["suite_b_multilength_scaling"]["position_buckets_T2048"]
    b_keys = ["pos_0_64", "pos_64_256", "pos_256_512", "pos_512_1024", "pos_1024_2048"]
    b_labels = ["0-64", "64-256", "256-512", "512-1024", "1024-2048"]
    xs = np.arange(len(b_keys))
    c_specs = [
        ("B0_DS_3Tier (T=512)", "B0: DeltaStream 3-Tier (O(1) Only)", "#2563eb", "--s"),
        ("T0_RoPE_TF (T=512)", "T0: RoPE Transformer (O(T) KV)", "#111827", "-o"),
        ("DS_ArchCoTrain (T=512)", "DS + Shared-QK Co-Trained", "#ea580c", "-^"),
        ("DS_DecoupledCoTrain (T=512)", "DS + Decoupled-QK Co-Trained", "#dc2626", "-P"),
    ]
    for key, lab, col, style in c_specs:
        if key not in buckets:
            continue
        ys = [buckets[key][bk] for bk in b_keys]
        ax.plot(xs, ys, style, color=col, label=lab, linewidth=2.2, markersize=6)
    ax.set_xticks(xs)
    ax.set_xticklabels(b_labels)
    ax.set_xlabel("Token Position Offset within 2048-Byte Passage")
    ax.set_ylabel("Mean BPC in Position Window (Lower = Better)")
    ax.set_title("C. Position-Bucketed BPC at T = 2048")
    ax.legend(loc="best")

    # ------------------------------------------------------------------
    # Panel D: GPU Persistent State KB vs Full Held-Out BPC @ T = 1024 (32,768 Bytes)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    sc_map = {r["method"]: r for r in data["suite_c_system_ram_inference"] if r["context_length"] == 1024}
    d_points = [
        ("T0_RoPE_TF_T512", "T0_RoPE_TF (T=512)", "T0: RoPE Transformer\n(4096 KB KV, 121 tok/s)", "#111827", (-130, -28)),
        ("B0_DS_LM_T512", "B0_DS_3Tier (T=512)", "B0: DeltaStream 3-Tier\n(127.1 KB GPU, 78 tok/s)", "#2563eb", (18, 12)),
        ("CoTrain_E5_RAM_INT8", "DS_ArchCoTrain (T=512)", "Shared-QK + E5 INT8 + RAM\n(82.1 KB GPU, 46 tok/s)", "#ea580c", (88, 6)),
        ("CoTrain_E8_RAM_TierAwareSVD", "DS_ArchCoTrain (T=512)", "Shared-QK + E8 SVD + RAM\n(64.5 KB GPU, 20 tok/s)", "#7c3aed", (-12, 26)),
        ("DecoupledCoTrain_RAM_BF16", "DS_DecoupledCoTrain (T=512)", "Decoupled-QK + BF16 + RAM\n(130.1 KB GPU, 49 tok/s)", "#dc2626", (45, -10)),
        ("DecoupledCoTrain_E5_RAM_INT8", "DS_DecoupledCoTrain (T=512)", "Decoupled-QK + E5 INT8 + RAM\n(85.1 KB GPU, 42 tok/s)", "#059669", (28, -28)),
    ]
    # Also include PostHoc E5-DF @ T=1024 (82.1 KB GPU)
    if "PostHoc_E5_DF" in len_bpc:
        ax.scatter(82.1, len_bpc["PostHoc_E5_DF"]["1024"], color="#9ca3af", marker="X", s=115, zorder=4)
        ax.annotate(
            "Post-Hoc E5-DF (No Co-Train)\n(82.1 KB GPU, BPC=2.0676)",
            (82.1, len_bpc["PostHoc_E5_DF"]["1024"]),
            textcoords="offset points",
            xytext=(12, -8),
            fontsize=7.6,
            color="#4b5563",
        )

    for sc_key, bpc_key, label_txt, col, xy_off in d_points:
        if sc_key not in sc_map or bpc_key not in len_bpc:
            continue
        r = sc_map[sc_key]
        gpu_kb = r["gpu_state_bytes"] / 1024.0
        bpc_val = len_bpc[bpc_key]["1024"] + (r["kld_vs_qat"] / np.log(2.0))
        ax.scatter(gpu_kb, bpc_val, color=col, s=135, edgecolors="white", linewidth=1.1, zorder=5)
        ax.annotate(
            label_txt,
            (gpu_kb, bpc_val),
            textcoords="offset points",
            xytext=xy_off,
            fontsize=7.4,
            fontweight="bold" if "Decoupled" in label_txt else "normal",
            arrowprops={"arrowstyle": "-", "color": col, "alpha": 0.45, "lw": 0.9},
        )

    ax.set_xscale("log")
    ax.set_xlim(38, 11000)
    ax.set_ylim(1.938, 2.084)
    ax.set_xlabel("Persistent GPU State / KV-Cache Memory @ T=1024 (KB, Log Scale)")
    ax.set_ylabel("Held-Out Contiguous BPC @ T=1024 (Lower = Better)")
    ax.set_title("D. Pareto Frontier @ T=1024: Strict O(1) GPU State vs Held-Out BPC")

    plt.tight_layout()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out_fig = PLOTS_DIR / "fig5_cotrain_lm_analysis.png"
    plt.savefig(out_fig, dpi=160)
    plt.close(fig)
    print(f"Saved Co-Training analysis figure -> {out_fig}")


if __name__ == "__main__":
    main()
