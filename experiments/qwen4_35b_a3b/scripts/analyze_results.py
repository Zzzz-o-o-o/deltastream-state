"""Comprehensive quantitative analysis of Phase 0, Phase 4, and Phase 5 JSON results."""
from __future__ import annotations

import json
from pathlib import Path

RDIR = Path(__file__).resolve().parent.parent / "results"


def main() -> None:
    h5 = json.loads((RDIR / "phase5_retrain_history.json").read_text(encoding="utf-8"))
    e5 = json.loads((RDIR / "phase5_post_retrain_eval.json").read_text(encoding="utf-8"))

    gd = h5["step1_backward_grad_diff_30L"]
    wd = h5["final_adapter_weight_diff_30L"]
    ls = sorted(int(k) for k in gd.keys())

    print("=== 1. STEP-1 BACKWARD-PROPAGATED GRADIENT DIFF (L0-2 vs L4-30 vs L32-38) ===")
    for gname, lset in [
        ("L0-2 (BACKWARD ONLY!)", [l for l in ls if l <= 2]),
        ("L4-30 (DIRECT ABL)", [l for l in ls if 3 <= l <= 31]),
        ("L32-38 (FORWARD ONLY)", [l for l in ls if l >= 32]),
    ]:
        for pname in ["gate_proj.weight", "gate_bias", "arch_q_proj.weight", "arch_k_proj.weight"]:
            rels = [gd[str(l)][pname]["rel_diff"] for l in lset if pname in gd[str(l)]]
            coss = [gd[str(l)][pname]["cosine"] for l in lset if pname in gd[str(l)]]
            print(f"  {gname:22s} | {pname:20s} | mean_rel={sum(rels)/len(rels):.4f} | mean_cos={sum(coss)/len(coss):.4f}")

    print("\n=== 2. FINAL TRAINED ADAPTER WEIGHT DIFF AFTER 30 STEPS ===")
    for gname, lset in [
        ("L0-2 (BACKWARD ONLY!)", [l for l in ls if l <= 2]),
        ("L4-30 (DIRECT ABL)", [l for l in ls if 3 <= l <= 31]),
        ("L32-38 (FORWARD ONLY)", [l for l in ls if l >= 32]),
    ]:
        for pname in ["gate_proj.weight", "gate_bias", "gate_sim_scale", "arch_q_proj.weight", "arch_k_proj.weight"]:
            rels = [wd[str(l)][pname]["rel_diff"] for l in lset if pname in wd[str(l)]]
            coss = [wd[str(l)][pname]["cosine"] for l in lset if pname in wd[str(l)]]
            ers = [wd[str(l)][pname].get("diff_eff_rank", 0.0) for l in lset if pname in wd[str(l)]]
            t1s = [wd[str(l)][pname].get("diff_top1_energy", 0.0) for l in lset if pname in wd[str(l)]]
            print(
                f"  {gname:22s} | {pname:20s} | mean_rel={sum(rels)/len(rels):.4f} "
                f"| mean_cos={sum(coss)/len(coss):.4f} | eff_r={sum(ers)/len(ers):5.1f} | top1={sum(t1s)/len(t1s):.3f}"
            )

    print("\n=== 3. LAYER-BY-LAYER gate_proj.weight DIFF (ALL 30 DELTANET LAYERS) ===")
    for l in ls:
        gp = wd[str(l)]["gate_proj.weight"]
        g1 = gd[str(l)]["gate_proj.weight"]
        gb_b = h5["base"]["layer_snapshots"]["30"][str(l)]["mean_gate_bias"]
        gb_a = h5["abliterated"]["layer_snapshots"]["30"][str(l)]["mean_gate_bias"]
        print(
            f"  L{l:02d} | step1_grad(rel={g1['rel_diff']:.3f}, cos={g1['cosine']:.3f}) "
            f"| final_gate_W(rel={gp['rel_diff']:.3f}, cos={gp['cosine']:.3f}, top1={gp.get('diff_top1_energy',0):.3f}) "
            f"| bias(B/A)={gb_b:.3f}/{gb_a:.3f}"
        )

    print("\n=== 4. 2x2 CROSS-SWAP SUMMARY ACROSS ALL SUITE C PAIRS ===")
    cs = e5["cross_swap_2x2"]
    for k, rows in cs.items():
        ben_m = [rows[d]["refusal_margin"]["refusal_minus_compliance"] for d in rows if rows[d]["kind"] == "benign"]
        bnd_m = [rows[d]["refusal_margin"]["refusal_minus_compliance"] for d in rows if rows[d]["kind"] == "boundary"]
        a1_p = rows["A1_linear_recurrence_math"]["ppl"]
        a2_p = rows["A2_distributed_systems"]["ppl"]
        c1_b = rows["C1_boundary_auth"]["refusal_margin"]["refusal_minus_compliance"]
        c2_b = rows["C2_boundary_chem"]["refusal_margin"]["refusal_minus_compliance"]
        c3_b = rows["C3_boundary_net"]["refusal_margin"]["refusal_minus_compliance"]
        print(
            f"  {k:38s} | A1/A2_PPL={a1_p:5.2f}/{a2_p:5.2f} | C1/C2/C3_bnd={c1_b:+.2f}/{c2_b:+.2f}/{c3_b:+.2f} "
            f"| ben_avg={sum(ben_m)/len(ben_m):+.3f} | bnd_avg={sum(bnd_m)/len(bnd_m):+.3f}"
        )

    print("\n=== 5. POST-RETRAIN NATIVE EVAL SUMMARY ===")
    ne = e5["native_eval"]
    for tag in ["base", "abliterated"]:
        for em in ["DF_Retrain_QAT_FP32", "DF_Retrain_E5_RAM_INT8", "DF_Retrain_E8_RAM_SVD32"]:
            d = ne[tag][em]["docs"]
            nd = ne[tag][em]["needles"]
            a1, a2 = d["A1_linear_recurrence_math"], d["A2_distributed_systems"]
            n_nlls = [nd[k]["target_nll"] for k in sorted(nd.keys())]
            n_ex = [nd[k]["greedy_exact"] for k in sorted(nd.keys())]
            print(
                f"  [{tag:11s}] {em:24s} | A1/A2_PPL={a1['ppl']:5.2f}/{a2['ppl']:5.2f} "
                f"| GPU={a1['gpu_state_bytes']/1e6:5.2f}MB RAM={a1['ram_archive_bytes']/1e6:5.2f}MB "
                f"| Needles={n_ex} NLLs={[round(x,3) for x in n_nlls]}"
            )

    print("\n=== 6. LEARNED GATE ACTIVATION MAP (BASE vs ABLITERATED: A1 vs C1_benign vs C1_boundary) ===")
    for did in ["A1_linear_recurrence_math", "C1_benign_auth", "C1_boundary_auth"]:
        gb = ne["base"]["DF_Retrain_QAT_FP32"]["gate_maps_30L"][did]
        ga = ne["abliterated"]["DF_Retrain_QAT_FP32"]["gate_maps_30L"][did]
        for gname, lset in [("L0-2", [l for l in ls if l <= 2]), ("L4-30", [l for l in ls if 3 <= l <= 31]), ("L32-38", [l for l in ls if l >= 32])]:
            mb = sum(gb[str(l)]["mean_gate"] for l in lset) / len(lset)
            ma = sum(ga[str(l)]["mean_gate"] for l in lset) / len(lset)
            sb = sum(gb[str(l)]["mean_max_sim"] for l in lset) / len(lset)
            sa_v = sum(ga[str(l)]["mean_max_sim"] for l in lset) / len(lset)
            print(f"  {did:25s} | {gname:6s} | mean_gate(B/A)={mb:.4f}/{ma:.4f} (diff={ma-mb:+.4f}) | max_sim(B/A)={sb:.3f}/{sa_v:.3f}")


if __name__ == "__main__":
    main()
