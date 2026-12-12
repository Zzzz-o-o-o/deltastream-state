"""Generate 6-panel comparative visualization (fig6_photon_comparison.png) across all 4 paradigms:
  1. Horizontal O(T) RoPE Transformer (MHA / GQA)
  2. Vertical Multi-Rate O(T/C) Fujitsu PHOTON (4x4 & 2x2, HierGen & RecGen)
  3. Strict O(1) Recurrent Original DeltaStream (B0)
  4. Strict O(1)-GPU + Tier-3 System-RAM Co-Trained / E8-DF-Retain DeltaStream
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
_ENV_ART = os.environ.get("ARTIFACT_DIR")
ARTIFACT_DIR = Path(_ENV_ART) if _ENV_ART else None


def main() -> None:
    lm_res = json.loads((RESULTS_DIR / "photon_lm_results.json").read_text(encoding="utf-8"))
    ms_res = json.loads((RESULTS_DIR / "photon_mqar_and_scaling_results.json").read_text(encoding="utf-8"))
    p4_res = json.loads((RESULTS_DIR / "phase4_longctx_results.json").read_text(encoding="utf-8"))
    dfa_res = json.loads((RESULTS_DIR / "phase4_df_archive_results.json").read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "axes.grid": True,
        "grid.alpha": 0.28,
    })

    fig, axes = plt.subplots(2, 3, figsize=(18.5, 10.8), dpi=160)
    fig.suptitle(
        "Controlled Cross-Paradigm Evaluation: RoPE Transformer vs DeltaStream vs Archive Co-Training vs Fujitsu PHOTON",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # ------------------------------------------------------------------
    # Panel (a): Multi-Length Held-Out English Byte-LM BPC (T = 256..2048)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    lengths = [256, 512, 1024, 2048]
    lb = lm_res["multilength_and_buckets"]["length_bpc"]
    series_a = [
        ("T0_RoPE_TF", "RoPE Transformer (O(T))", "#1f77b4", "o", "-"),
        ("B0_DS_3Tier", "Original DeltaStream B0 (O(1))", "#ff7f0e", "s", "--"),
        ("DS_DecoupledCoTrain", "DS Decoupled-CoTrain (O(1)+RAM)", "#2ca02c", "^", "-"),
        ("PHOTON_2x2_a0", "PHOTON 2x2 (a=0.0, HierGen)", "#9467bd", "D", "-"),
        ("PHOTON_4x4_a0p3", "PHOTON 4x4 (a=0.3, HierGen)", "#d62728", "P", "-"),
        ("PHOTON_4x4_a0", "PHOTON 4x4 (a=0.0, HierGen)", "#8c564b", "v", ":"),
    ]
    for key, label, col, mk, ls in series_a:
        ys = [lb[key][str(t)] for t in lengths]
        ax.plot(lengths, ys, label=label, color=col, marker=mk, linestyle=ls, linewidth=2.0, markersize=6)

    # Also overlay RecGen T=1024 & T=2048 for PHOTON 4x4 (a=0.3)
    rec_rows = lm_res["hiergen_vs_recgen_streaming"]
    rec_4x4_t = [r["context_length"] for r in rec_rows if r["model"] == "PHOTON_4x4_a0p3"]
    rec_4x4_y = [r["recgen_bpc"] for r in rec_rows if r["model"] == "PHOTON_4x4_a0p3"]
    ax.plot(rec_4x4_t, rec_4x4_y, label="PHOTON 4x4 (a=0.3, RecGen)", color="#e377c2", marker="X", linestyle="--", linewidth=2.0, markersize=7)

    ax.set_xscale("log", base=2)
    ax.set_xticks(lengths)
    ax.set_xticklabels([str(t) for t in lengths])
    ax.set_xlabel("Evaluation Context Length T (bytes)")
    ax.set_ylabel("Held-Out BPC (lower is better)")
    ax.set_title("(a) English Byte-LM Quality Scaling (~3.3M Params)")
    ax.legend(loc="center left", framealpha=0.92, fontsize=8.0)

    # ------------------------------------------------------------------
    # Panel (b): Within-Meta-Chunk Byte-Offset BPC Profile (PHOTON Mechanism)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    off_data = lm_res["within_meta_offset_bpc"]
    x16 = np.arange(16)
    ax.plot(x16, off_data["PHOTON_4x4_a0"]["offset_bpc"], label="PHOTON 4x4 (a=0.0)", color="#8c564b", marker="v", linestyle=":", linewidth=1.8)
    ax.plot(x16, off_data["PHOTON_4x4_a0p3"]["offset_bpc"], label="PHOTON 4x4 (a=0.3)", color="#d62728", marker="o", linestyle="-", linewidth=2.1)
    # Tile 2x2 (period 4) across 0..15 for direct visual alignment
    y2x2 = np.tile(off_data["PHOTON_2x2_a0"]["offset_bpc"], 4)
    ax.plot(x16, y2x2, label="PHOTON 2x2 (a=0.0, period=4)", color="#9467bd", marker="D", linestyle="--", linewidth=1.8)
    ax.axhline(lb["DS_DecoupledCoTrain"]["1024"], color="#2ca02c", linestyle="-.", linewidth=1.6, label="DS Decoupled-CoTrain mean")
    for bnd in [0, 4, 8, 12]:
        ax.axvline(bnd, color="#bbbbbb", linestyle=":", linewidth=1.0)
    ax.set_xticks(range(0, 16, 2))
    ax.set_xlabel("Byte Offset Within 16-Byte Meta-Context (k mod 16)")
    ax.set_ylabel("Position-Conditional BPC (lower is better)")
    ax.set_title("(b) Parallel Chunk-Boundary Bottleneck vs Local AR")
    ax.legend(loc="upper right", framealpha=0.92, fontsize=8.0)

    # ------------------------------------------------------------------
    # Panel (c): Decode-Heavy (128 in / 2048 out, B=16) State-TPM vs BPC
    # ------------------------------------------------------------------
    ax = axes[0, 2]
    de_rows = {r["model"]: r for r in lm_res["pf_de_serving_tpm_B16"] if r["regime"] == "DE_128in_2048out"}
    pareto_pts = [
        ("RoPE TF", lb["T0_RoPE_TF"]["2048"], de_rows["T0_RoPE_Transformer"]["tpm_gpu_state_k_tok_s_gib"], "#1f77b4", "o", (8, -4)),
        ("DS B0", lb["B0_DS_3Tier"]["2048"], de_rows["B0_DeltaStream_3Tier"]["tpm_gpu_state_k_tok_s_gib"], "#ff7f0e", "s", (9, 6)),
        ("DS CoTrain+RAM", lb["DS_DecoupledCoTrain"]["2048"], de_rows["DS_DecoupledCoTrain_E5_RAM"]["tpm_gpu_state_k_tok_s_gib"], "#2ca02c", "^", (9, -12)),
        ("PHOTON 2x2 Hier", lb["PHOTON_2x2_a0"]["2048"], de_rows["PHOTON_2x2_HierGen"]["tpm_gpu_state_k_tok_s_gib"], "#9467bd", "D", (-48, -16)),
        ("PHOTON 2x2 Rec", [r["recgen_bpc"] for r in rec_rows if r["model"] == "PHOTON_2x2_a0p3" and r["context_length"] == 2048][0], de_rows["PHOTON_2x2_RecGen"]["tpm_gpu_state_k_tok_s_gib"], "#7f7f7f", "d", (-88, -14)),
        ("PHOTON 4x4 Hier", lb["PHOTON_4x4_a0p3"]["2048"], de_rows["PHOTON_4x4_HierGen"]["tpm_gpu_state_k_tok_s_gib"], "#d62728", "P", (-80, -15)),
        ("PHOTON 4x4 Rec", [r["recgen_bpc"] for r in rec_rows if r["model"] == "PHOTON_4x4_a0p3" and r["context_length"] == 2048][0], de_rows["PHOTON_4x4_RecGen"]["tpm_gpu_state_k_tok_s_gib"], "#e377c2", "*", (-92, -5)),
    ]
    for lbl, bpc_val, tpm_val, col, mk, offset in pareto_pts:
        sz = 135 if mk == "*" else 90
        ax.scatter([bpc_val], [tpm_val], color=col, marker=mk, s=sz, zorder=5, edgecolors="black", linewidths=0.6)
        ax.annotate(lbl, (bpc_val, tpm_val), textcoords="offset points", xytext=offset, fontsize=8.3, fontweight="bold")

    ax.set_yscale("log")
    ax.set_xlim(1.75, 5.55)
    ax.set_ylim(100, 220000)
    ax.set_xlabel("T=2048 BPC (lower = higher LM quality)")
    ax.set_ylabel("DE State-TPM (K tok/s/GiB, log scale, higher = better)")
    ax.set_title("(c) Fujitsu TPM vs Quality Trade-Off (DE 128/2048, B=16)")

    # ------------------------------------------------------------------
    # Panel (d): MQAR Associative Recall Saturation (kv = 16..128)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    kv_conds = ["kv16_d32", "kv32_d32", "kv48_d64", "kv64_d64", "kv96_d64", "kv128_d64"]
    kv_nums = [16, 32, 48, 64, 96, 128]

    dfa_mqar = dfa_res["mqar_df_archive"]
    ph_mqar = ms_res["mqar_benchmark"]["saturation_eval"]

    def get_acc(rows, method_key):
        m = {r["condition"]: r["accuracy"] * 100.0 for r in rows if r["method"] == method_key}
        return [m[c] for c in kv_conds]

    ax.plot(kv_nums, get_acc(dfa_mqar, "T0_RoPE_TF"), label="RoPE Transformer (O(T))", color="#1f77b4", marker="o", linewidth=2.0)
    ax.plot(kv_nums, get_acc(dfa_mqar, "B0_DS_3Tier"), label="Original DeltaStream B0 (O(1))", color="#ff7f0e", marker="s", linestyle="--", linewidth=2.0)
    ax.plot(kv_nums, get_acc(dfa_mqar, "E8_DF_Retain_O1GPU"), label="DS + E8-DF-Retain (O(1) GPU + RAM)", color="#2ca02c", marker="^", linewidth=2.3)
    ax.plot(kv_nums, get_acc(ph_mqar, "PHOTON_2x2_HierGen"), label="PHOTON 2x2 (HierGen)", color="#9467bd", marker="D", linewidth=2.0)
    ax.plot(kv_nums, get_acc(ph_mqar, "PHOTON_4x4_HierGen"), label="PHOTON 4x4 (HierGen)", color="#d62728", marker="P", linewidth=2.0)
    ax.plot(kv_nums, get_acc(ph_mqar, "PHOTON_4x4_RecGen"), label="PHOTON 4x4 (RecGen)", color="#e377c2", marker="X", linestyle=":", linewidth=1.9)

    ax.axvline(32, color="#888888", linestyle=":", linewidth=1.2)
    ax.text(33.5, 92, "Train max\n(kv=32)", fontsize=8.0, color="#555555")
    ax.set_xticks(kv_nums)
    ax.set_ylim(-3, 105)
    ax.set_xlabel("Number of Key-Value Pairs Stored (num_kv)")
    ax.set_ylabel("Exact Recall Accuracy (%)")
    ax.set_title("(d) MQAR Exact Associative Recall (~700k Params)")
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.58), framealpha=0.92, fontsize=7.8)

    # ------------------------------------------------------------------
    # Panel (e): 128M-Scale (16L, d=768) GPU KV / State Memory (1k -> 128k)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    ctx_list = [1024, 4096, 8192, 32768, 131072]
    ctx_labels = ["1k", "4k", "8k", "32k", "128k"]

    p4_128m = [r for r in p4_res["gpu_scaling_1k_to_128k"] if r["scale"] == "128M_16L"]
    ph_128m = ms_res["gpu_scaling_128m_1k_to_128k"]

    def get_mem_series(rows, model_name):
        m = {r["context_length"]: r["state_or_kv_mb"] for r in rows if r["model"] == model_name}
        return [m[t] for t in ctx_list]

    mem_specs = [
        (p4_128m, "TF_MHA", "RoPE TF MHA (O(T))", "#1f77b4", "o", "-"),
        (p4_128m, "TF_GQA", "RoPE TF GQA-4 (O(T))", "#17becf", "o", "--"),
        (ph_128m, "PHOTON_4x4_HierGen", "PHOTON 4x4 HierGen (O(T/4))", "#d62728", "P", "-"),
        (ph_128m, "PHOTON_2x2_RecGen", "PHOTON 2x2 RecGen (O(T/4))", "#9467bd", "D", "--"),
        (ph_128m, "PHOTON_4x4_RecGen", "PHOTON 4x4 RecGen (O(T/16), 64x<TF!)", "#e377c2", "*", "-"),
        (p4_128m, "DS_B0_BF16", "DeltaStream B0 (Strict O(1) = 1.22 MB)", "#ff7f0e", "s", "-"),
        (p4_128m, "DS_E5_Retain_O1GPU", "DS E5-Retain (Strict O(1) = 0.81 MB)", "#2ca02c", "^", "-."),
    ]
    for src_rows, mkey, lbl, col, mk, ls in mem_specs:
        ax.plot(ctx_list, get_mem_series(src_rows, mkey), label=lbl, color=col, marker=mk, linestyle=ls, linewidth=2.0)

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(ctx_list)
    ax.set_xticklabels(ctx_labels)
    ax.set_xlabel("Context Length T (tokens)")
    ax.set_ylabel("GPU KV-Cache / Recurrent State (MB, log)")
    ax.set_title("(e) 128M (16L) GPU State/KV Footprint (RTX 4060)")
    ax.legend(loc="upper left", framealpha=0.92, fontsize=7.6)

    # ------------------------------------------------------------------
    # Panel (f): 128M-Scale (16L, d=768) RTX 4060 Decode Throughput (tok/s)
    # ------------------------------------------------------------------
    ax = axes[1, 2]

    def get_tps_series(rows, model_name):
        m = {r["context_length"]: (np.nan if r["oom"] else r["decode_tps"]) for r in rows if r["model"] == model_name}
        return [m[t] for t in ctx_list]

    tps_specs = [
        (ph_128m, "PHOTON_4x4_RecGen", "PHOTON 4x4 RecGen (16 tok/step)", "#e377c2", "*", "-"),
        (ph_128m, "PHOTON_4x4_HierGen", "PHOTON 4x4 HierGen (16 tok/step)", "#d62728", "P", "--"),
        (ph_128m, "PHOTON_2x2_RecGen", "PHOTON 2x2 RecGen (4 tok/step)", "#9467bd", "D", "-"),
        (p4_128m, "TF_GQA", "RoPE TF GQA-4 (1 tok/step)", "#17becf", "o", "--"),
        (p4_128m, "TF_MHA", "RoPE TF MHA (1 tok/step, 6.4GB KV)", "#1f77b4", "o", "-"),
        (p4_128m, "DS_B0_BF16", "DeltaStream B0 (O(1) flat)", "#ff7f0e", "s", "-"),
    ]
    for src_rows, mkey, lbl, col, mk, ls in tps_specs:
        ax.plot(ctx_list, get_tps_series(src_rows, mkey), label=lbl, color=col, marker=mk, linestyle=ls, linewidth=2.1)

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(ctx_list)
    ax.set_xticklabels(ctx_labels)
    ax.set_xlabel("Context Length T (tokens)")
    ax.set_ylabel("Single-Stream Decode Throughput (tok/s, log)")
    ax.set_title("(f) 128M (16L) RTX 4060 Decode Speed (1k -> 128k)")
    ax.legend(loc="lower left", framealpha=0.92, fontsize=7.8)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out_png = PLOTS_DIR / "fig6_photon_comparison.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)

    if ARTIFACT_DIR is not None and ARTIFACT_DIR.exists():
        shutil.copy2(out_png, ARTIFACT_DIR / "fig6_photon_comparison.png")
    print(f"Saved comparative plot -> {out_png}", flush=True)


if __name__ == "__main__":
    main()
