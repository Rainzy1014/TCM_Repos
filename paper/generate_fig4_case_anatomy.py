"""
Generate high-readability Main Fig. 4 (fig4_case_anatomy.pdf/.png):
Dual twin-formula case analysis on Cold-Start (1L-Linear, 0%-missing-herb controls):
  - Panel A: Verified success case (Shenqi Wan vs. Qiju Dihuang Wan, CKD PMID:38660700)
  - Panel B: Diagnostic failure case (Xiao Jianzhong Tang vs. Guizhi Tang, GB/T 31773 schema loss)
Compact 11.6 x 4.45 inch canvas with crisp, zero-overlap typography.
"""

import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

ROOT = Path(os.environ.get("TCM_ROOT", str(Path(__file__).resolve().parents[1])))
FIG_DIR = ROOT / "paper/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.6,
    "axes.labelsize": 8.8,
    "axes.linewidth": 0.95,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 7.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def plot_fig4_case_anatomy():
    ckd_ranks = [
        ("Herb-IDF kNN",       26, 27),
        ("C1: Graph Only",     30, 22),
        ("A2: MeanPool",       15, 23),
        ("A1-untrunc (8/8)",   10, 22),
        ("A1-cov-full (8/8)",   9, 22),
        ("A1-cov-mech (8/8)",   8, 16),
        ("B2: WholeFull",       6, 23),
        ("A2-AttnPool (set)",   4, 14),
    ]
    cag_ranks = [
        ("C1: Graph Only", 58, 18, 102, 116),
        ("A1-cov-full",    48, 34,  89, 104),
        ("B1: Raw Macro",  47, 30,  89, 104),
        ("B2: WholeFull",  40, 20,  79,  81),
    ]

    fig = plt.figure(figsize=(11.6, 4.45))
    gs = fig.add_gridspec(
        2, 2,
        height_ratios=[1.12, 1.18],
        width_ratios=[1.0, 1.0],
        hspace=0.14,
        wspace=0.22,
    )

    # ── Panel A Top Card ──
    ax_a1 = fig.add_subplot(gs[0, 0])
    ax_a1.set_xlim(-0.15, 10.15)
    ax_a1.set_ylim(-0.15, 10.15)
    ax_a1.axis("off")

    ax_a1.add_patch(patches.FancyBboxPatch(
        (0.0, 0.0), 10.0, 10.0, boxstyle="round,pad=0.10",
        fc="#F8FAFC", ec="#1D4ED8", lw=1.25
    ))
    ax_a1.text(
        5.0, 9.30, "A. Success Case: Shenqi vs. Qiju (Jaccard = 0.60)",
        ha="center", va="center", fontsize=9.4, fontweight="bold", color="#1E3A8A"
    )
    ax_a1.text(
        5.0, 8.32, "CKD (Renal Fibrosis Models, PMID:38660700 / 40929884)",
        ha="center", va="center", fontsize=7.6, fontweight="bold", color="#0F766E"
    )

    ax_a1.add_patch(patches.FancyBboxPatch(
        (0.24, 6.25), 9.52, 1.50, boxstyle="round,pad=0.06",
        fc="#EFF6FF", ec="#93C5FD", lw=0.85
    ))
    ax_a1.text(
        5.0, 7.00,
        "Shared 6-Herb Liuwei Core (75%):\nDi Huang, Shan Zhu Yu, Shan Yao, Ze Xie, Moutan, Poria",
        ha="center", va="center", fontsize=7.2, fontweight="bold", color="#1E40AF"
    )

    # Left green card
    ax_a1.add_patch(patches.FancyBboxPatch(
        (0.24, 0.28), 4.58, 5.65, boxstyle="round,pad=0.06",
        fc="#ECFDF5", ec="#059669", lw=1.0
    ))
    ax_a1.text(2.53, 5.38, "Shenqi Wan (Test, 0 Labels)", ha="center", va="center",
               fontsize=7.8, fontweight="bold", color="#065F46")
    ax_a1.text(2.53, 4.22, "+2 Herbs: Gui Zhi, Fu Zi", ha="center", va="center",
               fontsize=7.4, fontweight="bold", color="#047857")
    ax_a1.text(2.53, 2.90, "A1-cov (8/8): #8-#10\n(retains Fu Zi)", ha="center", va="center",
               fontsize=7.2, color="#334155")
    ax_a1.text(2.53, 1.18, "B2 Whole-Formula: #6\n(widest gap 17; Attn #4/#14)", ha="center", va="center",
               fontsize=7.2, fontweight="bold", color="#064E3B")

    # Right orange card
    ax_a1.add_patch(patches.FancyBboxPatch(
        (5.18, 0.28), 4.58, 5.65, boxstyle="round,pad=0.06",
        fc="#FFF7ED", ec="#D97706", lw=1.0
    ))
    ax_a1.text(7.47, 5.38, "Qiju Dihuang Wan (Twin)", ha="center", va="center",
               fontsize=7.8, fontweight="bold", color="#9A3412")
    ax_a1.text(7.47, 4.22, "+2 Herbs: Gou Qi Zi, Ju Hua", ha="center", va="center",
               fontsize=7.4, fontweight="bold", color="#B45309")
    ax_a1.text(7.47, 2.90, "A1-cov (8/8): #16-#22\n(shared core narrows gap)", ha="center", va="center",
               fontsize=7.2, color="#334155")
    ax_a1.text(7.47, 1.18, "B2 Whole-Formula:\nNourish Liver-Yin -> #23", ha="center", va="center",
               fontsize=7.4, fontweight="bold", color="#7C2D12")

    # ── Panel A Bottom Dumbbell ──
    ax_a2 = fig.add_subplot(gs[1, 0])
    y_a = np.arange(len(ckd_ranks))
    for i, (mlbl, rt, r2) in enumerate(ckd_ranks):
        good = rt < r2
        col_line = "#059669" if good else "#DC2626"
        ax_a2.plot([rt, r2], [i, i], color=col_line, lw=2.0, alpha=0.9, zorder=2)
        ax_a2.scatter(rt, i, color="#059669", edgecolor="black", s=48, zorder=4,
                      label="Shenqi (Recorded CKD, model)" if i == 0 else "")
        ax_a2.scatter(r2, i, color="#F59E0B", marker="s", edgecolor="black", s=42, zorder=4,
                      label="Qiju (Unrecorded Twin)" if i == 0 else "")
        if rt <= r2:
            ax_a2.text(rt - 0.9, i, f"#{rt}", ha="right", va="center",
                       fontsize=7.9, fontweight="bold", color="#065F46")
            ax_a2.text(r2 + 0.9, i, f"#{r2}", ha="left", va="center",
                       fontsize=7.8, color="#9A3412")
        else:
            ax_a2.text(r2 - 0.9, i, f"#{r2}", ha="right", va="center",
                       fontsize=7.8, color="#9A3412")
            ax_a2.text(rt + 0.9, i, f"#{rt} (inv.)", ha="left", va="center",
                       fontsize=7.8, fontweight="bold", color="#DC2626")

    ax_a2.axvspan(0, 10.5, color="#DCFCE7", alpha=0.45, zorder=0)
    ax_a2.axvline(10.5, color="#16A34A", ls="--", lw=0.95, zorder=1)
    ax_a2.text(5.2, -0.68, "Top-10", ha="center", va="center",
               fontsize=7.8, fontweight="bold", color="#15803D")
    ax_a2.set_yticks(y_a)
    ax_a2.set_yticklabels([r[0] for r in ckd_ranks], fontsize=8.1)
    ax_a2.set_ylim(len(ckd_ranks) + 0.55, -1.05)
    ax_a2.set_xlim(0, 46)
    ax_a2.set_xlabel("CKD Rank (of 1,749 disease nodes; lower = better)", fontsize=8.4)
    ax_a2.grid(axis="x", ls="--", alpha=0.3)
    ax_a2.legend(loc="lower right", fontsize=6.8, frameon=True, facecolor="white", framealpha=0.96, handletextpad=0.4)

    # ── Panel B Top Card ──
    ax_b1 = fig.add_subplot(gs[0, 1])
    ax_b1.set_xlim(-0.15, 10.15)
    ax_b1.set_ylim(-0.15, 10.15)
    ax_b1.axis("off")

    ax_b1.add_patch(patches.FancyBboxPatch(
        (0.0, 0.0), 10.0, 10.0, boxstyle="round,pad=0.10",
        fc="#FEF2F2", ec="#DC2626", lw=1.25
    ))
    ax_b1.text(
        5.0, 9.30, "B. Failure Case: Schema Loss (In-Graph Jaccard = 1.0)",
        ha="center", va="center", fontsize=9.1, fontweight="bold", color="#991B1B"
    )
    ax_b1.text(
        5.0, 8.32, "Atrophic Gastritis (Rat Model, PMID:36610165) & Injury",
        ha="center", va="center", fontsize=7.6, fontweight="bold", color="#9A3412"
    )

    ax_b1.add_patch(patches.FancyBboxPatch(
        (0.24, 6.00), 9.52, 1.76, boxstyle="round,pad=0.06",
        fc="#FFFFFF", ec="#EF4444", lw=0.95
    ))
    ax_b1.text(
        5.0, 7.20, "GB/T 31773 Audit: Yi Tang in Other_Ingredients (41/1,085 omitted)",
        ha="center", va="center", fontsize=7.1, fontweight="bold", color="#991B1B"
    )
    ax_b1.text(
        5.0, 6.40, "Dosage recorded: 0/8,478 rows (2x Paeonia ratio also missing)",
        ha="center", va="center", fontsize=7.1, fontweight="bold", color="#1E293B"
    )

    # Left yellow card
    ax_b1.add_patch(patches.FancyBboxPatch(
        (0.24, 0.28), 4.58, 5.40, boxstyle="round,pad=0.06",
        fc="#FFFBEB", ec="#D97706", lw=0.95
    ))
    ax_b1.text(2.53, 5.10, "Effect of Missing Data", ha="center", va="center",
               fontsize=7.8, fontweight="bold", color="#92400E")
    ax_b1.text(2.53, 3.55, "Identical 5-herb input:\nGui Zhi, Bai Shao, Sheng Jiang,\nDa Zao, Gan Cao (no Yi Tang)",
               ha="center", va="center", fontsize=7.0, fontweight="bold", color="#1E293B")
    ax_b1.text(2.53, 1.25, "Models did not recover\nexpected rank (#40-#58)", ha="center", va="center",
               fontsize=7.2, color="#78350F")

    # Right gray card
    ax_b1.add_patch(patches.FancyBboxPatch(
        (5.18, 0.28), 4.58, 5.40, boxstyle="round,pad=0.06",
        fc="#FFFFFF", ec="#94A3B8", lw=0.95
    ))
    ax_b1.text(7.47, 5.10, "Compounding Train Noise", ha="center", va="center",
               fontsize=7.8, fontweight="bold", color="#334155")
    ax_b1.text(7.47, 3.45, "Guizhi Tang (Train) absorbed\nPMID:40810222 (Jiawei Huangqi\nGuizhi substring collision)",
               ha="center", va="center", fontsize=6.9, color="#475569")
    ax_b1.text(7.47, 1.20, "Takeaway: Full non-herb\n& dosage schemas matter", ha="center", va="center",
               fontsize=7.1, fontweight="bold", color="#991B1B")

    # ── Panel B Bottom Dumbbell ──
    ax_b2 = fig.add_subplot(gs[1, 1])
    y_b = np.arange(len(cag_ranks))
    for i, (mlbl, rx, rg, sx, sg) in enumerate(cag_ranks):
        ax_b2.plot([rg, rx], [i - 0.17, i - 0.17], color="#DC2626", lw=2.0, alpha=0.9, zorder=2)
        ax_b2.scatter(rx, i - 0.17, color="#DC2626", edgecolor="black", s=48, zorder=4,
                      label="XJZ (CAG, PMID:36610165)" if i == 0 else "")
        ax_b2.scatter(rg, i - 0.17, color="#64748B", marker="s", edgecolor="black", s=42, zorder=4,
                      label="Guizhi (Train Substring)" if i == 0 else "")
        ax_b2.text(rg - 2.2, i - 0.17, f"#{rg}", ha="right", va="center", fontsize=7.8, color="#475569")
        ax_b2.text(rx + 2.2, i - 0.17, f"#{rx}", ha="left", va="center",
                   fontsize=7.9, fontweight="bold", color="#B91C1C")

        ax_b2.plot([sx, sg], [i + 0.21, i + 0.21], color="#94A3B8", lw=1.2, ls=":", zorder=2)
        ax_b2.scatter(sx, i + 0.21, color="#F97316", marker="^", edgecolor="black", s=38, zorder=3,
                      label="XJZ Injury (PMID:36122518)" if i == 0 else "")
        if i >= 2:
            # Place left of triangle on rows 2-3 so lower-right legend has 0 overlap!
            ax_b2.text(min(sx, sg) - 2.8, i + 0.21, f"XJZ #{sx} / GZ #{sg}", ha="right", va="center",
                       fontsize=7.2, color="#9A3412")
        else:
            ax_b2.text(max(sx, sg) + 2.6, i + 0.21, f"XJZ #{sx} / GZ #{sg}", ha="left", va="center",
                       fontsize=7.2, color="#9A3412")

    ax_b2.axvspan(0, 10.5, color="#FEE2E2", alpha=0.35, zorder=0)
    ax_b2.axvline(10.5, color="#DC2626", ls="--", lw=0.95, zorder=1)
    ax_b2.text(5.2, -0.62, "Top-10", ha="center", va="center",
               fontsize=7.5, fontweight="bold", color="#991B1B")
    ax_b2.set_yticks(y_b)
    ax_b2.set_yticklabels([r[0] for r in cag_ranks], fontsize=8.2)
    ax_b2.set_ylim(len(cag_ranks) - 0.35, -0.90)
    ax_b2.set_xlim(0, 168)
    ax_b2.set_xlabel("Gastritis & Injury Rank (of 1,749 disease nodes; lower = better)", fontsize=8.4)
    ax_b2.grid(axis="x", ls="--", alpha=0.3)
    ax_b2.legend(loc="lower right", fontsize=6.9, frameon=True, facecolor="white", framealpha=0.96)

    fig.savefig(FIG_DIR / "fig4_case_anatomy.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(FIG_DIR / "fig4_case_anatomy.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Saved crisp zero-overlap fig4_case_anatomy.pdf & .png")


if __name__ == "__main__":
    plot_fig4_case_anatomy()
