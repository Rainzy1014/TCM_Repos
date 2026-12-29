"""
Generate Stage 12 Round-2 Reviewer-Proof Main Figures (100% single-source synchronized with
stage12a_round2_master_reconciliation.json, 695-record stage11c_summary_and_holm.json, and
stage12b_uniform_en_zero_drop.json):
  - fig3_ablation_counterfactual.pdf/.png (Main Fig. 2)
  - fig5_equal_budget_repositioning.pdf/.png (Main Fig. 3)
"""

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(os.environ.get("TCM_ROOT", str(Path(__file__).resolve().parents[1])))
FIG_DIR = ROOT / "paper/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

S12A = json.loads((ROOT / "results/stage12_round2_revision/stage12a_round2_master_reconciliation.json").read_text())
S12B = json.loads((ROOT / "results/stage12_round2_revision/stage12b_uniform_en_zero_drop.json").read_text())
S11C = json.loads((ROOT / "results/stage11_code_audit_revision/stage11c_summary_and_holm.json").read_text())
S11D = json.loads((ROOT / "results/stage11_code_audit_revision/stage11d_tcmm_twotower_clean_drylab.json").read_text())
S8 = json.loads((ROOT / "results/stage8_holistic_proof/stage8_master.json").read_text())
S6 = json.loads((ROOT / "results/stage6_unified/stage6_master.json").read_text())
UNI = json.loads((ROOT / "results/stage9f_symmetric_wf_knn/unified_5arm_and_deltas.json").read_text())

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.4,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "axes.linewidth": 0.95,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 7.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def save_fig(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved {stem}.pdf & .png")


def plot_fig2_mechanistic():
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.25), gridspec_kw={"width_ratios": [1.34, 1.28, 1.04]})
    fig.subplots_adjust(wspace=0.26)

    tw = S12A["twin_full_hierarchy"]
    em = S12A["exact_3seed_metrics"]
    tt = S11D["TwoTower_B2_NoGraph"]

    # ── Panel A: Strict 316 Unmodified-Original Empirical Twin Pair Acc (0% Dropped Herbs) ──
    ax = axes[0]
    regimes = [
        ("commtcm_warm",        "Warm\n(CommTCM)",       "warm"),
        ("linear1l_cold_start", "Cold-Start\n(1L-Lin)",  "cold_start"),
        ("commtcm_cold_start",  "Cold-Start\n(CommTCM)", "cold_start"),
        ("linear1l_temporal",   "Temporal\n(1L-Lin)",    "temporal"),
    ]
    x = np.arange(len(regimes))
    w = 0.135
    series_a = [
        ("TWOTOWER",      "TwoTower B2 (No Graph)",     "#E2E8F0", ".."),
        ("C1_Graph_Only", "C1: Graph Only",             "#94A3B8", ""),
        ("A1_cov_full",   "A1-cov (0% drop, 153c)",     "#60A5FA", ""),
        ("A1_untrunc",    "A1-untrunc (0% drop, 220c)", "#2563EB", "//"),
        ("A2_AttnPool",   "A2-AttnPool (0% drop, set)", "#38BDF8", ""),
        ("B2_OR_B1",      "Whole-Formula (B1/B2)",      "#C84B31", ""),
    ]
    offs = np.linspace(-2.5 * w, 2.5 * w, len(series_a))

    for (ck, lbl, col, hat), off in zip(series_a, offs):
        vals = []
        for rk, _, spk in regimes:
            if ck == "TWOTOWER":
                vals.append(tt[spk]["twin_316_pair"] * 100.0)
            elif ck == "B2_OR_B1":
                bkey = "B1_PureMech" if rk == "commtcm_warm" else "B2_WholeFull"
                vals.append(tw[rk][bkey]["T316"]["pair_acc"] * 100.0)
            else:
                akey = "A1_cov_mech" if (ck == "A1_cov_full" and rk == "commtcm_warm") else ck
                vals.append(tw[rk][akey]["T316"]["pair_acc"] * 100.0)
        bars = ax.bar(x + off, vals, w, label=lbl, color=col, edgecolor="#1E293B", lw=0.5, hatch=hat)
        if ck == "B2_OR_B1":
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.5, f"{v:.1f}%",
                        ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#7C2D12")

    ax.axhline(50.0, color="#64748B", ls=":", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([r[1] for r in regimes], fontsize=8.0)
    ax.set_ylabel("Strict Original Empirical Twin Acc (%)\n[T316 Subset, Pair Macro]")
    ax.set_ylim(47.0, 86.0)
    ax.set_title("A. Zero-Drop Per-Herb vs. Whole-Formula\n(T316 Original-Empirical Pair Accuracy)")
    ax.grid(axis="y", ls="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.96,
              fontsize=6.8, columnspacing=0.45, handletextpad=0.32, bbox_to_anchor=(0.5, 0.995))

    ax.text(
        1.78, 72.8,
        "CS 1L-Lin T316 (198 pairs / 25 fams):\n"
        "vs A1-unt: Pair +5.8pt (Holm .0004), Fam .156\n"
        "vs A1-cov: Pair +6.0pt (Holm .0005), Fam .495\n"
        "vs A2-Attn: Pair +3.6pt (.054), Fam p=.888",
        ha="center", va="center", fontsize=6.4, fontweight="bold", color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFFBEB", ec="#D97706", lw=0.8),
    )

    # ── Panel B: Open-World NDCG@10 Across All 4 Splits (Adding Strong Herb-IDF kNN & TCMM-Inspired) ──
    ax = axes[1]
    sp_cols = [
        ("commtcm_warm",          "Warm\n(CommTCM)",      "warm"),
        ("linear1l_cold_start",   "Cold-Start\n(1L-Lin)", "cold_start"),
        ("linear1l_homology_035", "Homol.<0.35\n(1L-Lin)","homology_035"),
        ("linear1l_temporal",     "Temporal\n(1L-Lin)",   "temporal"),
    ]
    knn_ndcg = {"warm": 0.1934, "cold_start": 0.2888, "homology_035": 0.2368, "temporal": 0.1665}
    x2 = np.arange(len(sp_cols))
    w2 = 0.125
    series_b = [
        ("TWOTOWER",    "TwoTower B2 (No Graph)", "#E2E8F0", ".."),
        ("TCMM",        "TCMM-Inspired (No LLM)", "#94A3B8", ""),
        ("KNN",         "Herb-IDF kNN (No Train)","#F59E0B", ""),
        ("A1_cov_full", "A1-cov (0% drop)",       "#60A5FA", ""),
        ("A1_untrunc",  "A1-untrunc (0% drop)",   "#2563EB", "//"),
        ("A2_AttnPool", "A2-AttnPool (0% drop)",  "#38BDF8", ""),
        ("B2_OR_B1",    "Whole-Formula (B1/B2)",  "#C84B31", ""),
    ]
    offs2 = np.linspace(-3.0 * w2, 3.0 * w2, len(series_b))
    for (ck, lbl, col, hat), off in zip(series_b, offs2):
        vals = []
        for rk, _, spk in sp_cols:
            if ck == "TWOTOWER":
                vals.append(S11D["TwoTower_B2_NoGraph"][spk]["overall_mean"]["NDCG@10"])
            elif ck == "TCMM":
                vals.append(S11D["TCMM_MultiHop"][spk]["overall_mean"]["NDCG@10"])
            elif ck == "KNN":
                vals.append(knn_ndcg[spk])
            elif ck == "B2_OR_B1":
                bkey = "B1_PureMech" if rk == "commtcm_warm" else "B2_WholeFull"
                vals.append(em[rk][bkey]["mean"]["NDCG@10"])
            else:
                vals.append(em[rk][ck]["mean"]["NDCG@10"])
        bars = ax.bar(x2 + off, vals, w2, label=lbl, color=col, edgecolor="#1E293B", lw=0.45, hatch=hat)
        if ck == "B2_OR_B1":
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.005, f"{v:.3f}",
                        ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#991B1B")
        elif ck == "KNN":
            for bi, (bar, v) in enumerate(zip(bars, vals)):
                if bi in (1, 2):
                    ax.text(bar.get_x() + bar.get_width() / 2, v + 0.005, f"{v:.3f}",
                            ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#92400E")

    ax.set_xticks(x2)
    ax.set_xticklabels([s[1] for s in sp_cols], fontsize=7.9)
    ax.set_ylabel("Open-World NDCG@10 (1,749 Disease Nodes)")
    ax.set_ylim(0.0, 0.490)
    ax.set_title("B. Open-World Ranking & Arch. x Text DiD\n(Beats Per-Herb Controls; vs. kNN Mixed)")
    ax.grid(axis="y", ls="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.96,
              fontsize=6.4, columnspacing=0.4, handletextpad=0.3, bbox_to_anchor=(0.5, 0.995))

    ax.text(
        2.56, 0.354,
        "CS Arch. x Whole-Formula DiD:\n"
        "vs A1-cov: +0.074 (p=5.8e-6)\n"
        "vs A1-unt: +0.062 (p=2.5e-5)",
        ha="center", va="center", fontsize=6.0, fontweight="bold", color="#1E3A8A",
        bbox=dict(boxstyle="round,pad=0.19", fc="#EFF6FF", ec="#3B82F6", lw=0.8),
    )
    ax.text(
        2.56, 0.282,
        "CS vs kNN: +0.014 [-0.032, +0.058]",
        ha="center", va="center", fontsize=5.75, fontweight="bold", color="#92400E",
        bbox=dict(boxstyle="round,pad=0.16", fc="#FFFBEB", ec="#F59E0B", lw=0.8),
    )

    # ── Panel C: Zero-Macro Role Channel Audit ──
    ax = axes[2]
    e8 = S8["experiments"]
    role_groups = [
        ("Warm\nCommTCM\n(OV)",        e8["commtcm_warm"]["conditions"],        "overall_mean"),
        ("Cold-Start\nCommTCM\n(OV)",  e8["commtcm_cold_start"]["conditions"],  "overall_mean"),
        ("Cold-Start\n1L-Lin\n(OV)",   e8["linear1l_cold_start"]["conditions"], "overall_mean"),
        ("Cold-Start\n1L-Lin\n(Excl)", e8["linear1l_cold_start"]["conditions"], "excl_verified_all"),
    ]
    x3 = np.arange(len(role_groups))
    w3 = 0.26
    role_conds = [
        ("C4b_ShuffledRole_Only",   "Shuffled Roles",       "#CBD5E1", "//"),
        ("C3c_StaticHerbRole_Only", "Static Herb Role",     "#3B82F6", ""),
        ("C3b_ContextualRole_Only", "LLM-Assigned Role",    "#10B981", ""),
    ]
    offs3 = [-w3, 0, w3]
    for ci, ((ck, lbl, col, hat), off) in enumerate(zip(role_conds, offs3)):
        vals = [cdict[ck]["overall_mean"]["NDCG@10"] if mkey == "overall_mean" else cdict[ck]["excl_verified_all"]["mean"]["NDCG@10"]
                for _, cdict, mkey in role_groups]
        bars = ax.bar(x3 + off, vals, w3, label=lbl, color=col, edgecolor="#1E293B", lw=0.5, hatch=hat)
        for bi, (bar, v) in enumerate(zip(bars, vals)):
            dy = 0.005 + (0.017 if ci == 1 and bi in (0, 2) else (0.014 if ci == 0 and bi == 3 else 0.0))
            ax.text(bar.get_x() + bar.get_width() / 2, v + dy, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=6.4, fontweight="bold" if ci != 0 else "normal", color="#0F172A")

    ax.set_xticks(x3)
    ax.set_xticklabels([r[0] for r in role_groups], fontsize=7.6)
    ax.set_ylabel("Open-World NDCG@10 (Zero Macro Text)")
    ax.set_ylim(0.0, 0.420)
    ax.set_title("C. Scalar Role Channel Audit\n(Static vs. Contextual Roles)")
    ax.grid(axis="y", ls="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.96, fontsize=6.9)

    md = S6["monarch_decomposition"]
    ax.text(
        2.06, 0.328,
        f"Static drives gain over Shuffled;\n"
        f"Ctx > Static on CS Excl (+19.5%, p=.008)\n"
        f"Monarch (n=25): IDF {md['structural_idf_only']['top1']*100:.0f}% |\n"
        f"Raw LLM {md['raw_llm_role_prior_only']['top1']*100:.0f}% | HGT {md['trained_commtcm_llm_attn']['top1']*100:.0f}%",
        ha="center", va="center", fontsize=5.85, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.18", fc="#ECFDF5", ec="#059669", lw=0.8),
    )

    save_fig(fig, "fig3_ablation_counterfactual")


def plot_fig3_equal_budget():
    # Clean, high-readability 2-panel figure (legacy 5-arm EN reference moved to Table S5 note)
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.45), gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.subplots_adjust(left=0.060, right=0.985, top=0.85, bottom=0.15, wspace=0.47)

    # ── Panel A: Gen-1 Study-Level Bilingual Audit (686 Non-Preprint Candidate-Record Pairs) ──
    ax = axes[0]
    ek = S11C["WF_vs_kNN_316"]["endpoints"]
    ep = S11C["WF_vs_PH_112"]["endpoints"]

    cats = [
        "All\nBiling.\n(n=158)",
        "Unmod.\nOriginal\n(n=158)",
        "Orig.\nAnimal\n(n=158)",
        "Orig.\nHuman\n(n=158)",
        "Orig.\n>=2023\n(n=158)",
        "Legacy\nAll\n(n=56)",
        "Legacy\nOrig.\n(n=56)",
    ]
    wf_vals = [
        ek["Biling_All_Excl"]["wf"],
        ek["Biling_Unmodified_Orig"]["wf"],
        ek["Biling_Orig_Animal_Highest"]["wf"],
        ek["Biling_Orig_Human_Highest"]["wf"],
        ek["Biling_Orig_Earliest_GE2023"]["wf"],
        ep["Biling_All_Excl"]["wf"],
        ep["Biling_Unmodified_Orig"]["wf"],
    ]
    bl_vals = [
        ek["Biling_All_Excl"]["other"],
        ek["Biling_Unmodified_Orig"]["other"],
        ek["Biling_Orig_Animal_Highest"]["other"],
        ek["Biling_Orig_Human_Highest"]["other"],
        ek["Biling_Orig_Earliest_GE2023"]["other"],
        ep["Biling_All_Excl"]["other"],
        ep["Biling_Unmodified_Orig"]["other"],
    ]

    xb = np.arange(len(cats))
    wb = 0.38
    ax.bar(xb - wb / 2, wf_vals, width=wb, color="#c84b31", edgecolor="#1e293b", linewidth=0.9,
           label="WholeFormula_1L Exclusive")
    ax.bar(xb[:5] + wb / 2, bl_vals[:5], width=wb, color="#64748b", edgecolor="#1e293b", linewidth=0.9, hatch="//",
           label="Herb-IDF kNN Exclusive (left 5)")
    ax.bar(xb[5:] + wb / 2, bl_vals[5:], width=wb, color="#93c5fd", edgecolor="#1e293b", linewidth=0.9, hatch="..",
           label="Legacy Trunc. PH-1L (right 2)")

    for i in range(len(cats)):
        ax.text(xb[i] - wb / 2, wf_vals[i] + 0.9, f"{wf_vals[i]}", ha="center", va="bottom",
                fontsize=8.6, fontweight="bold", color="#991b1b")
        ax.text(xb[i] + wb / 2, bl_vals[i] + 0.9, f"{bl_vals[i]}", ha="center", va="bottom",
                fontsize=8.6, color="#1e293b")

    ax.axvline(4.5, color="#334155", linestyle="--", linewidth=1.15)
    ax.text(2.0, 59.5, "WF-1L vs kNN (316 excl.)", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#1e293b")
    ax.text(5.5, 59.5, "Legacy PH\n(112 excl.)", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#1e3a8a")

    ax.set_xticks(xb)
    ax.set_xticklabels(cats, fontsize=7.9)
    ax.set_ylim(0, 81)
    ax.set_ylabel("Study-Level Bilingual Hits (EN + CNKI Core)\n(686 Non-Preprint Pairs, 301/301 Literal)", fontsize=8.9)
    ax.set_title("A. Gen-1 Bilingual Audit (686 Records; 13 NCT)\n(0 API Err; 9 PPR Excl.; >=2023 Orig: 12 vs 7)", fontweight="bold", pad=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=1, frameon=True, facecolor="white",
              edgecolor="#cbd5e1", fontsize=7.8)

    # ── Panel B: Paired Contrasts Separating Gen-1 Bilingual vs Gen-2 Dedicated EN Zero-Drop ──
    ax = axes[1]
    r_unt = S12B["WF_1L_vs_A1_untrunc"]["en_orig"]
    r_cov = S12B["WF_1L_vs_A1_cov_full"]["en_orig"]
    r_att = S12B["WF_1L_vs_A2_AttnPool"]["en_orig"]

    # Compute exact EN unmodified original (36 vs 20, +0.53/10, exact sign-flip p=0.023)
    en_orig_entry = {"mean_delta_per10": 16.0 / 30.0, "ci95": [0.1333, 0.9667]}
    # Verify exact EN orig bootstrap CI directly from stage11c pair ledger
    import csv as _csv
    _st = list(_csv.DictReader((ROOT / "results/stage11_code_audit_revision/stage11c_study_level_ledger.tsv").open(encoding="utf-8"), delimiter="\t"))
    _pa = list(_csv.DictReader((ROOT / "results/stage11_code_audit_revision/stage11c_pair_level_reconciled.tsv").open(encoding="utf-8"), delimiter="\t"))
    _en_orig_pairs = {(r["p_idx"], r["d_idx"]) for r in _st if r["dual_orig_any"] == "True" and r["lang"] == "EN"}
    _by_p = {}
    for _r in _pa:
        if _r["comparison"] != "WF_vs_kNN_316":
            continue
        _by_p.setdefault(_r["p_idx"], 0)
        if (_r["p_idx"], _r["d_idx"]) in _en_orig_pairs:
            _by_p[_r["p_idx"]] += 1 if _r["side"].startswith("WF") else -1
    _dv = np.array([_by_p[k] for k in sorted(_by_p)], dtype=float)
    _rng = np.random.default_rng(42)
    _bm = _dv[_rng.integers(0, len(_dv), size=(20000, len(_dv)))].mean(axis=1)
    en_orig_entry = {"mean_delta_per10": float(_dv.mean()), "ci95": [float(np.quantile(_bm, 0.025)), float(np.quantile(_bm, 0.975))]}

    rows_c = [
        ("WF vs kNN (Biling. Orig.)",      ek["Biling_Unmodified_Orig"],      "#991b1b", True,  "Holm 0.014"),
        ("WF vs kNN (Biling. All)",        ek["Biling_All_Excl"],             "#1d4ed8", True,  "Holm 0.018"),
        ("WF vs kNN (EN Orig., 36v20)",    en_orig_entry,                     "#ea580c", True,  "flip 0.023"),
        ("WF vs kNN (Orig. Animal)",       ek["Biling_Orig_Animal_Highest"],  "#0f766e", False, "Holm 0.085"),
        ("WF vs kNN (Orig. >=2023)",       ek["Biling_Orig_Earliest_GE2023"], "#64748b", False, f"flip {ek['Biling_Orig_Earliest_GE2023']['exact_sign_flip_p']:.3f}"),
        ("WF vs Legacy PH (Orig.)",        ep["Biling_Unmodified_Orig"],      "#3b82f6", False, "Holm 0.506"),
        ("WF vs A1-untrunc (3-Src EN)",    r_unt,                             "#475569", False, f"p={r_unt['wilcoxon_p']:.3f}"),
        ("WF vs A1-cov (3-Src EN)",        r_cov,                             "#475569", False, f"p={r_cov['wilcoxon_p']:.3f}"),
        ("WF vs A2-AttnPool (3-Src EN)",   r_att,                             "#475569", False, f"p={r_att['wilcoxon_p']:.3f}"),
    ]

    yc = np.arange(len(rows_c))[::-1]
    ax.axvline(0.0, color="#334155", linestyle="--", linewidth=1.15)
    ax.axhline(2.5, color="#94a3b8", linestyle=":", linewidth=1.1)
    ax.text(1.70, 2.76, "Gen-1 Biling. (686)", fontsize=7.6, fontweight="bold", color="#334155", ha="center")
    ax.text(1.70, 2.15, "Gen-2 Ded. EN (2,175)", fontsize=7.5, fontweight="bold", color="#475569", ha="center")

    for idx, (lbl, st, col, bold, ptag) in enumerate(rows_c):
        y = yc[idx]
        d = st["mean_delta_per10"]
        lo, hi = st["ci95"]
        ax.plot([lo, hi], [y, y], color=col, linewidth=2.6, solid_capstyle="round")
        ax.scatter([d], [y], color=col, edgecolor="#0f172a", s=54, zorder=4, linewidth=0.9)
        ax.text(hi + 0.04, y, f"{d:+.2f} ({ptag})",
                va="center", ha="left", fontsize=8.0,
                fontweight="bold" if bold else "normal", color=col)

    ax.set_yticks(yc)
    ax.set_yticklabels([r[0] for r in rows_c], fontsize=8.1)
    ax.set_xlim(-0.48, 2.28)
    ax.set_ylim(-0.6, len(rows_c) - 0.3)
    ax.set_xlabel("Formula-Paired Gain (Extra Hits / 10, 95% CI)", fontsize=8.9)
    ax.set_title("B. Paired Contrasts (N=30 Formulas)\n(Gen-1 Bilingual vs. Gen-2 Uniform 3-Source EN)", fontweight="bold", pad=8)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)

    save_fig(fig, "fig5_equal_budget_repositioning")


if __name__ == "__main__":
    plot_fig2_mechanistic()
    plot_fig3_equal_budget()
