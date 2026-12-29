"""
Generate Upgraded 3-Panel Main Fig. 3 (fig5_equal_budget_repositioning.pdf/.png)
100% single-source synchronized from:
  - stage11c_summary_and_holm.json (Gen-1 Bilingual 686 non-preprint records)
  - stage12b_uniform_en_zero_drop.json (Gen-2 Dedicated 3-Source EN 2,175 records)
  - stage18c_results.json (Gen-3 Disjoint Stratified 30-Formula 4-Arm 2,925 records:
    Ridge+B2, Ridge+A1-untrunc, 1L-Linear HGT+B2, Herb-IDF kNN; ALL 1,200 slots!)
"""

import csv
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

S11C = json.loads((ROOT / "results/stage11_code_audit_revision/stage11c_summary_and_holm.json").read_text())
S12B = json.loads((ROOT / "results/stage12_round2_revision/stage12b_uniform_en_zero_drop.json").read_text())
S18C = json.loads((ROOT / "results/stage18_v15_revision/stage18c_results.json").read_text())

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.8,
    "axes.titlesize": 10.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.6,
    "axes.linewidth": 1.0,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "legend.fontsize": 8.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def main():
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 3.85), gridspec_kw={"width_ratios": [1.18, 0.96, 1.16]})
    fig.subplots_adjust(wspace=0.56)

    ek = S11C["WF_vs_kNN_316"]["endpoints"]
    ep = S11C["WF_vs_PH_112"]["endpoints"]
    g3 = S18C["gen3_disjoint_4arm_audit"]
    at = g3["arm_totals_of_300"]

    # ── Panel A: Gen-1 Bilingual Exclusive Audit (Established 30 Formulas) ──
    ax = axes[0]
    cats = ["All\nBiling.\n(158)", "Unmod.\nOrig.\n(158)", "Orig.\nAnim.\n(158)", "Orig.\nHum.\n(158)", "Orig.\n>=23\n(158)", "Leg.\nOrig.\n(56)"]
    wf_v = [
        ek["Biling_All_Excl"]["wf"],
        ek["Biling_Unmodified_Orig"]["wf"],
        ek["Biling_Orig_Animal_Highest"]["wf"],
        ek["Biling_Orig_Human_Highest"]["wf"],
        ek["Biling_Orig_Earliest_GE2023"]["wf"],
        ep["Biling_Unmodified_Orig"]["wf"],
    ]
    bl_v = [
        ek["Biling_All_Excl"]["other"],
        ek["Biling_Unmodified_Orig"]["other"],
        ek["Biling_Orig_Animal_Highest"]["other"],
        ek["Biling_Orig_Human_Highest"]["other"],
        ek["Biling_Orig_Earliest_GE2023"]["other"],
        ep["Biling_Unmodified_Orig"]["other"],
    ]
    xb = np.arange(len(cats))
    wb = 0.38
    ax.bar(xb - wb / 2, wf_v, wb, color="#c84b31", edgecolor="#1e293b", lw=0.9, label="WF-1L HGT Excl.")
    ax.bar(xb[:5] + wb / 2, bl_v[:5], wb, color="#64748b", edgecolor="#1e293b", lw=0.9, hatch="//", label="Herb-IDF kNN (left 5)")
    ax.bar(xb[5:] + wb / 2, bl_v[5:], wb, color="#93c5fd", edgecolor="#1e293b", lw=0.9, hatch="..", label="Legacy PH-1L (right)")
    for i in range(len(cats)):
        ax.text(xb[i] - wb / 2, wf_v[i] + 1.0, str(wf_v[i]), ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#991b1b")
        ax.text(xb[i] + wb / 2, bl_v[i] + 1.0, str(bl_v[i]), ha="center", va="bottom", fontsize=8.6, color="#1e293b")
    ax.axvline(4.5, color="#334155", ls="--", lw=1.1)
    ax.set_xticks(xb)
    ax.set_xticklabels(cats, fontsize=8.1)
    ax.set_ylim(0, 74)
    ax.set_ylabel("Exclusive Pairs w/ Qualifying Studies")
    ax.set_title("A. Gen-1 Bilingual Audit (Dev-30)\n(686 Non-Preprint; 301/301 Literal)", pad=7)
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=7.6)

    # ── Panel B: Gen-3 Disjoint Stratified 4-Arm Audit (True Absolute Hits / 300) ──
    ax = axes[1]
    arm_order = [
        ("HGT_B2", "1L-Lin HGT\n+ B2", "#c84b31"),
        ("Ridge_B2", "Ridge\n+ B2", "#2563eb"),
        ("Herb_kNN", "Herb-IDF\nkNN", "#64748b"),
        ("Ridge_A1u", "Ridge\n+ A1-unt", "#93c5fd"),
    ]
    xg = np.arange(len(arm_order))
    wg = 0.36
    orig_v = [at[k]["orig"] for k, _, _ in arm_order]
    all_v = [at[k]["all"] for k, _, _ in arm_order]
    cols_g = [c for _, _, c in arm_order]
    pre_v = [at[k]["pre23_orig"] for k, _, _ in arm_order]
    post_v = [at[k]["post22_orig"] for k, _, _ in arm_order]

    ax.bar(xg - wg / 2, all_v, wg, color=cols_g, alpha=0.45, edgecolor="#1e293b", lw=0.85, hatch="..", label="All Qualifying (/300)")
    ax.bar(xg + wg / 2, pre_v, wg, color=cols_g, edgecolor="#1e293b", lw=0.9, label="Orig. <=2022 (/300)")
    ax.bar(xg + wg / 2, post_v, wg, bottom=pre_v, color=cols_g, edgecolor="#1e293b", lw=0.9, hatch="//", alpha=0.85, label="Orig. >=2023 (/300)")
    for i in range(len(arm_order)):
        ax.text(xg[i] - wg / 2, all_v[i] + 0.7, str(all_v[i]), ha="center", va="bottom", fontsize=8.4, color="#334155")
        ax.text(xg[i] + wg / 2, orig_v[i] + 0.7, str(orig_v[i]), ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#0f172a")
    ax.set_xticks(xg)
    ax.set_xticklabels([lbl for _, lbl, _ in arm_order], fontsize=8.2)
    ax.set_ylim(0, 44)
    ax.set_ylabel("True Verified Hits / 300 Top-10 Slots")
    ax.set_title("B. Gen-3 Disjoint 4-Arm Audit (30 New P)\n(15 Unrec/15 Rec; 592 Union, 2,925 EN)", pad=7)
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=7.4)

    # ── Panel C: Paired Contrasts Across All 3 Generations ──
    ax = axes[2]
    r_unt = S12B["WF_1L_vs_A1_untrunc"]["en_orig"]
    r_cov = S12B["WF_1L_vs_A1_cov_full"]["en_orig"]
    r_att = S12B["WF_1L_vs_A2_AttnPool"]["en_orig"]
    g3c = g3["contrasts"]

    rows_c = [
        ("G1: WF vs kNN (Bil. Orig)", ek["Biling_Unmodified_Orig"], "#991b1b", True, "Holm .014"),
        ("G1: WF vs kNN (Bil. All)", ek["Biling_All_Excl"], "#1d4ed8", True, "Holm .018"),
        ("G1: WF vs kNN (Orig >=23)", ek["Biling_Orig_Earliest_GE2023"], "#64748b", False, "flip .344"),
        ("G2: WF vs A1-unt (EN)", r_unt, "#475569", False, "p=.469"),
        ("G2: WF vs A1-cov (EN)", r_cov, "#475569", False, "p=.672"),
        ("G2: WF vs A2-Attn (EN)", r_att, "#475569", False, "p=1.00"),
        ("G3: Ridge B2 vs A1u (EN)", g3c["Ridge_B2_vs_Ridge_A1u"]["orig"], "#2563eb", False, "flip .234"),
        ("G3: Ridge B2 vs HGT (EN)", g3c["Ridge_B2_vs_HGT_B2"]["orig"], "#0f766e", False, "flip .795"),
        ("G3: Ridge B2 vs kNN (EN)", g3c["Ridge_B2_vs_Herb_kNN"]["orig"], "#64748b", False, "flip .617"),
        ("G3: HGT B2 vs kNN (EN)", g3c["HGT_B2_vs_Herb_kNN"]["orig"], "#c84b31", False, "flip .188"),
    ]
    yc = np.arange(len(rows_c))[::-1]
    ax.axvline(0.0, color="#334155", ls="--", lw=1.15)
    ax.axhline(6.5, color="#94a3b8", ls=":", lw=1.0)
    ax.axhline(3.5, color="#94a3b8", ls=":", lw=1.0)

    for idx, (lbl, st, col, bold, ptag) in enumerate(rows_c):
        y = yc[idx]
        d = st["mean_delta_per10"]
        lo, hi = st["ci95"]
        ax.plot([lo, hi], [y, y], color=col, lw=2.5, solid_capstyle="round")
        ax.scatter([d], [y], color=col, edgecolor="#0f172a", s=50, zorder=4, lw=0.85)
        ax.text(hi + 0.04, y, f"{d:+.2f} ({ptag})", va="center", ha="left", fontsize=7.9,
                fontweight="bold" if bold else "normal", color=col)

    ax.set_yticks(yc)
    ax.set_yticklabels([r[0] for r in rows_c], fontsize=8.3)
    ax.set_xlim(-0.42, 2.25)
    ax.set_ylim(-0.6, len(rows_c) - 0.3)
    ax.set_xlabel("Paired Gain (Extra Orig. Hits / 10, 95% CI)")
    ax.set_title("C. Formula-Paired Contrasts (N=30)\n(Gen-1 Bil. | Gen-2 EN | Gen-3 Disj. EN)", pad=7)
    ax.grid(axis="x", ls="--", alpha=0.35)
    ax.set_axisbelow(True)

    fig.savefig(FIG_DIR / "fig5_equal_budget_repositioning.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(FIG_DIR / "fig5_equal_budget_repositioning.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Saved upgraded 3-panel fig5_equal_budget_repositioning.pdf & .png!")


if __name__ == "__main__":
    main()
