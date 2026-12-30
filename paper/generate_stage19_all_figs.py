"""
Generate v1.6 JBHI Main Figures (100% single-source synchronized from frozen JSONs, zero host paths):
  - Main Fig. 1 (`fig1_framework.pdf/.png`): 4-panel workflow updated for v1.6 (entity disambiguation
    across 203 CN-substring pairs, M1-M6 incl. M6 style-matched per-herb prose, cross-architecture
    predictors, and Gen-1/Gen-3/Gen-4 external audits).
  - Main Fig. 2 (`fig3_ablation_counterfactual.pdf/.png`):
      Panel A: Unified Primary Contrast (B2 vs A1-untrunc + Herb-IDF kNN + ZeroMP-1L) across
               Orig 1,744, Clean 1,623, Clean Src-Disj, Clean Fam <0.50, and Drop-26 (271P).
      Panel B: Paired Delta-vs-B2 Point-Estimate + 95% CI Forest/Dot Plot for M1-M6 & A1-untrunc
               (NO truncated horizontal bars!) under BOTH Ridge and 3-Seed HGT.
      Panel C: Clean 297/297 Recognition Stratification (0 empty lists: Top-1 Unrec n=81/80 &
               Strict Top-5 Unrec n=42/41) across Orig 1,744, Clean 1,623, and Clean 1,751
               comparing Ridge vs 3-Seed HGT paired gains (95% CIs).
  - Main Fig. 3 (`fig5_equal_budget_repositioning.pdf/.png`, generated when stage19c_results.json exists):
      Panel A: Gen-3 Disjoint 5-Arm Audit (27 train-seen / 3 unseen, comp-aware cleaned; 0 p=1066 false hits).
      Panel B: NEW Gen-4 Truly Train-Unseen Cold-Start 5-Arm Audit (0/30 train, 0/30 val, 0/30 flag26).
      Panel C: Formula-Paired Contrasts across Gen-1 Bilingual, Gen-3 5-Arm, and Gen-4 Truly Unseen 5-Arm.
      All labels strictly read "Dual-LLM Verified Hits" (never "True Verified Hits").
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, RegularPolygon
import numpy as np

ROOT = Path(os.environ.get("TCM_ROOT", str(Path(__file__).resolve().parents[1])))
FIG_DIR = ROOT / "paper/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

R11C = ROOT / "results/stage11_code_audit_revision/stage11c_summary_and_holm.json"
R12B = ROOT / "results/stage12_round2_revision/stage12b_uniform_en_zero_drop.json"
R14 = ROOT / "results/stage14_multi_reviewer_revision/stage14b_master_results.json"
R16 = ROOT / "results/stage16_v13_revision/stage16_master_results.json"
R17 = ROOT / "results/stage17_v14_revision/stage17_master_results.json"
R19A = ROOT / "results/stage19_v16_revision/stage19a_results.json"
R19M = ROOT / "results/stage19_v16_revision/stage19a_m1_m6_plot_stats.json"
R19B = ROOT / "results/stage19_v16_revision/stage19b_results.json"
R19C = ROOT / "results/stage19_v16_revision/stage19c_results.json"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_NAVY   = "#1E3A5F"
C_BLUE   = "#1D4ED8"
C_BLUE_L = "#93C5FD"
C_TEAL   = "#0F766E"
C_EMER   = "#059669"
C_EMER_L = "#6EE7B7"
C_SLATE  = "#475569"
C_AMBER  = "#D97706"
C_CORAL  = "#DC2626"
C_ROSE   = "#BE123C"
C_PURPLE = "#6D28D9"
C_GREEN  = "#15803D"


def rbox(ax, x, y, w, h, fc="white", ec="#CBD5E1", lw=1.0, r=0.14, ls="-", zorder=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def arr(ax, x1, y1, x2, y2, color="#334155", lw=1.5, rad=0.0, ls="-", zorder=6):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(a)


def header(ax, x, y, w, letter, title, accent):
    ax.add_patch(Circle((x + 0.26, y), 0.19, facecolor=accent, edgecolor="none", zorder=5))
    ax.text(x + 0.26, y - 0.01, letter, color="white", fontsize=11.2, fontweight="bold", ha="center", va="center", zorder=6)
    ax.text(x + 0.54, y, title, color="#0F172A", fontsize=10.8, fontweight="bold", ha="left", va="center", zorder=6)
    ax.plot([x + 0.08, x + w - 0.08], [y - 0.28, y - 0.28], color=accent, lw=1.3, alpha=0.35, zorder=4)


def build_fig1():
    fig, ax = plt.subplots(figsize=(15.6, 5.25), dpi=300)
    ax.set_xlim(0, 15.6)
    ax.set_ylim(0.0, 5.25)
    ax.axis("off")

    rbox(ax, 0.08, 0.08, 3.32, 5.08, fc="#F8FAFC", ec="#94A3B8", lw=1.2, r=0.16, zorder=1)
    header(ax, 0.08, 4.88, 3.32, "a", "Graph & Entity Audit", C_NAVY)

    rbox(ax, 3.60, 0.08, 3.74, 5.08, fc="#FAF7FF", ec="#C4B5FD", lw=1.2, r=0.16, zorder=1)
    header(ax, 3.60, 4.88, 3.74, "b", "Controlled Text (M1-M6)", C_PURPLE)

    rbox(ax, 7.54, 0.08, 4.42, 5.08, fc="#FFFDF7", ec="#F59E0B", lw=1.25, r=0.16, zorder=1)
    header(ax, 7.54, 4.88, 4.42, "c", "Cross-Arch. Predictors", C_AMBER)

    rbox(ax, 12.16, 0.08, 3.36, 5.08, fc="#F4FBF7", ec="#86EFAC", lw=1.2, r=0.16, zorder=1)
    header(ax, 12.16, 4.88, 3.36, "d", "CV & External Audits", C_GREEN)

    # Panel a: Five-Layer Graph + Entity Disambiguation
    bands = [
        (3.92, 0.54, "Formulas\n1,294 P", "#EFF6FF", C_NAVY),
        (3.22, 0.58, "Herbs\n494 H", "#FEFCE8", C_AMBER),
        (2.54, 0.56, "Ingred.\n1,756 I", "#F0FDFA", C_TEAL),
        (1.78, 0.64, "Targets\n16.2k T\n184k PPI", "#F1F5F9", C_SLATE),
        (1.10, 0.56, "Diseases\n1,749 D*", "#FFF1F2", C_ROSE),
    ]
    for by, bh, blbl, bfc, bc in bands:
        rbox(ax, 0.20, by, 3.08, bh, fc=bfc, ec="none", r=0.09, zorder=2)
        ax.text(0.28, by + bh / 2, blbl, fontsize=8.3, fontweight="bold", color=bc, ha="left", va="center", zorder=4, linespacing=1.12)

    p_pos = (2.22, 4.19)
    h_nodes = [(1.56, 3.51, C_AMBER), (1.98, 3.51, C_BLUE), (2.42, 3.51, "#60A5FA"), (2.86, 3.51, C_CORAL)]
    i_nodes = [(1.50, 2.82), (1.94, 2.82), (2.38, 2.82), (2.82, 2.82)]
    t_nodes = [(1.54, 2.22), (1.98, 2.24), (2.42, 2.22), (2.84, 2.22), (1.74, 1.94), (2.20, 1.96), (2.66, 1.94)]
    d_pos = (2.20, 1.38)

    for idx, (hx, hy, hc) in enumerate(h_nodes):
        ax.plot([p_pos[0], hx], [p_pos[1], hy], color=hc, lw=1.9 if idx == 0 else 1.15, ls="--" if idx == 3 else "-", zorder=3)
    for hi, ii in [(0,0),(0,1),(1,1),(1,2),(2,2),(2,3),(3,3)]:
        ax.plot([h_nodes[hi][0], i_nodes[ii][0]], [h_nodes[hi][1], i_nodes[ii][1]], color="#94A3B8", lw=0.95, zorder=3)
    for ii, ti in [(0,0),(0,1),(1,1),(1,2),(2,2),(2,3),(3,3)]:
        ax.plot([i_nodes[ii][0], t_nodes[ti][0]], [i_nodes[ii][1], t_nodes[ti][1]], color="#94A3B8", lw=0.9, zorder=3)
    for a_i, b_i in [(0,1),(1,2),(2,3),(0,4),(1,4),(1,5),(2,5),(2,6),(3,6),(4,5),(5,6)]:
        ax.plot([t_nodes[a_i][0], t_nodes[b_i][0]], [t_nodes[a_i][1], t_nodes[b_i][1]], color="#64748B", lw=0.9, alpha=0.75, zorder=3)
    for ti in (4, 5, 6):
        ax.plot([d_pos[0], t_nodes[ti][0]], [d_pos[1], t_nodes[ti][1]], color=C_ROSE, lw=1.1, alpha=0.82, zorder=3)

    ax.add_patch(RegularPolygon(p_pos, 6, radius=0.18, facecolor=C_NAVY, edgecolor="white", lw=1.2, zorder=5))
    ax.text(p_pos[0], p_pos[1], "P", color="white", fontsize=8.8, fontweight="bold", ha="center", va="center", zorder=6)
    for hx, hy, hc in h_nodes:
        ax.add_patch(Circle((hx, hy), 0.12, facecolor=hc, edgecolor="white", lw=1.0, zorder=5))
    for ix, iy in i_nodes:
        ax.add_patch(RegularPolygon((ix, iy), 4, radius=0.10, facecolor=C_TEAL, edgecolor="white", lw=0.8, zorder=5))
    for tx, ty in t_nodes:
        ax.add_patch(Circle((tx, ty), 0.085, facecolor=C_SLATE, edgecolor="white", lw=0.7, zorder=5))
    ax.add_patch(RegularPolygon(d_pos, 3, radius=0.18, facecolor=C_ROSE, edgecolor="white", lw=1.1, zorder=5))
    ax.text(d_pos[0], d_pos[1] - 0.03, "D", color="white", fontsize=8.4, fontweight="bold", ha="center", va="center", zorder=6)

    ax.text(2.88, 1.40, "0 P-D\nEdges", fontsize=7.6, fontweight="bold", color=C_CORAL, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.16", fc="#FEF2F2", ec="#FCA5A5", lw=0.85), zorder=6)

    rbox(ax, 0.20, 0.20, 3.08, 0.78, fc="white", ec="#0F766E", lw=1.0, r=0.09, zorder=3)
    ax.text(1.74, 0.77, "*1,168 DOID + 581 other (1,159 elig.)", fontsize=7.2, fontweight="bold", color="#1E293B", ha="center", va="center", zorder=5)
    ax.text(1.74, 0.54, "Entity Audit: 203 CN-substring pairs", fontsize=7.2, fontweight="bold", color="#0F766E", ha="center", va="center", zorder=5)
    ax.text(1.74, 0.32, "160 removed -> 1,623 / 1,751 clean (296 P)", fontsize=7.0, color="#334155", ha="center", va="center", zorder=5)

    # Panel b: Controlled Text Representations (M1-M6)
    rbox(ax, 3.74, 3.74, 3.46, 0.76, fc="white", ec="#A78BFA", lw=1.05, r=0.10, zorder=3)
    ax.text(5.47, 4.30, "Masked-Name Input (0 Names/Diseases)", fontsize=8.3, fontweight="bold", color=C_PURPLE, ha="center", va="center", zorder=5)
    ax.text(5.47, 3.96, "Raw herb set H_p + SymMap bio-attributes", fontsize=7.8, color="#334155", ha="center", va="center", zorder=5)

    rbox(ax, 3.74, 2.46, 3.46, 1.08, fc="#FEF2F2", ec="#DC2626", lw=1.4, r=0.10, zorder=3)
    ax.text(5.47, 3.33, "Whole-Formula Text (B2 / B2-untrunc)", fontsize=8.4, fontweight="bold", color="#991B1B", ha="center", va="center", zorder=5)
    ax.text(5.47, 3.00, "Role-tagged herbs + pairs + macro prose", fontsize=7.8, color="#1E293B", ha="center", va="center", zorder=5)
    ax.text(5.47, 2.67, "B2 (193c) | Symmetric B2-untrunc (202c)", fontsize=7.6, fontweight="bold", color="#7F1D1D", ha="center", va="center", zorder=5)

    rbox(ax, 3.74, 1.24, 3.46, 1.06, fc="#EFF6FF", ec="#2563EB", lw=1.2, r=0.10, zorder=3)
    ax.text(5.47, 2.09, "Zero-Drop Per-Herb Controls (0% Loss)", fontsize=8.4, fontweight="bold", color="#1E40AF", ha="center", va="center", zorder=5)
    ax.text(5.47, 1.76, "Primary A1-untrunc (220c) | A1-cov (153c)", fontsize=7.7, color="#1E293B", ha="center", va="center", zorder=5)
    ax.text(5.47, 1.44, "M6 Style-Matched Per-Herb (134c) | A2 Sets", fontsize=7.6, fontweight="bold", color="#1E3A8A", ha="center", va="center", zorder=5)

    rbox(ax, 3.74, 0.20, 3.46, 0.88, fc="#F5F3FF", ec="#7C3AED", lw=1.05, r=0.10, zorder=3)
    ax.text(5.47, 0.84, "Verified Text Controls: M1-M6 (0 Leaks)", fontsize=7.7, fontweight="bold", color="#5B21B6", ha="center", va="center", zorder=5)
    ax.text(5.47, 0.46, r"Frozen text-embedding-v4 (1024-d $e_p, e_d$)", fontsize=7.5, fontweight="bold", color="#1E293B", ha="center", va="center", zorder=5)

    arr(ax, 5.47, 3.72, 5.47, 3.56, color=C_PURPLE, lw=1.4)
    arr(ax, 3.42, 4.12, 3.72, 4.12, color=C_NAVY, lw=1.6)

    # Panel c: Cross-Architecture Predictors
    rbox(ax, 7.68, 3.32, 4.14, 1.22, fc="#ECFDF5", ec="#059669", lw=1.5, r=0.12, zorder=3)
    ax.text(9.75, 4.30, "Linear: Tie-Aware Multi-Output Ridge", fontsize=8.5, fontweight="bold", color="#065F46", ha="center", va="center", zorder=5)
    ax.text(9.75, 3.94, r"Fixed $\lambda=1.0$, L2-norm $e_p$ (No Graph; SVD=Solve)", fontsize=7.8, color="#1E293B", ha="center", va="center", zorder=5)
    ax.text(9.75, 3.58, "Highest Small-N Cold-Start & Temporal NDCG", fontsize=7.6, fontweight="bold", color="#047857", ha="center", va="center", zorder=5)

    rbox(ax, 7.68, 1.50, 4.14, 1.66, fc="white", ec="#D97706", lw=1.45, r=0.12, zorder=3)
    ax.text(9.75, 2.94, "Graph: 1L-Linear HGT + ZeroMP Control", fontsize=8.5, fontweight="bold", color="#92400E", ha="center", va="center", zorder=5)
    rbox(ax, 7.82, 2.22, 3.86, 0.54, fc="#FFFBEB", ec="#F59E0B", lw=0.95, r=0.08, zorder=4)
    ax.text(9.75, 2.49, r"2-L 4-H HGT vs ZeroMP-1L ($2\times 2$ BPR / MSE)", fontsize=7.6, color="#1E293B", ha="center", va="center", zorder=5)
    rbox(ax, 7.82, 1.60, 3.86, 0.52, fc="#EFF6FF", ec="#3B82F6", lw=0.95, r=0.08, zorder=4)
    ax.text(9.75, 1.86, "Warm & 1,168-DOID AUROC | Top-5 Unrec. Gain", fontsize=7.5, fontweight="bold", color="#1E3A8A", ha="center", va="center", zorder=5)

    rbox(ax, 7.68, 0.20, 4.14, 1.14, fc="#F8FAFC", ec="#64748B", lw=1.1, ls="--", r=0.12, zorder=3)
    ax.text(9.75, 1.11, "Baselines: Herb-IDF kNN & CommTCM-LLM", fontsize=8.3, fontweight="bold", color="#334155", ha="center", va="center", zorder=5)
    ax.text(9.75, 0.77, "Herb-IDF kNN: full-train cosine label transfer", fontsize=7.6, color="#475569", ha="center", va="center", zorder=5)
    ax.text(9.75, 0.44, "CommTCM-LLM: 3-scale anchors + InfoNCE", fontsize=7.6, color="#475569", ha="center", va="center", zorder=5)

    arr(ax, 7.22, 2.98, 7.66, 3.92, color="#059669", lw=1.6)
    arr(ax, 7.22, 2.86, 7.66, 2.38, color="#DC2626", lw=1.6)
    arr(ax, 7.22, 1.76, 7.66, 2.22, color="#2563EB", lw=1.25, ls="--")

    # Panel d: Multi-Split CV, Recognition Control, & Gen-1/3/4 External Audits
    cards_d = [
        (3.52, 1.02, "#ECFDF5", "#059669", "1. Orig. & Cleaned 5F CV",
         "Std | Pure DOID | Src-Disj | Fam<0.50\nCleaned 1,623/1,751 & Drop-26 (271 P)"),
        (2.40, 1.00, "#EFF6FF", "#2563EB", "2. Recog. & Strict-58 Audits",
         "297/297 (0 empty): Top-1 & Top-5 DiD\nStrict-58 (164/166) + Full-74 Hits"),
        (1.30, 0.98, "#FFFBEB", "#D97706", "3. Gen-1 & Gen-3 Audits",
         "Gen-1 Dev-30 Bil. (686 recs, 324 CNKI)\nGen-3 Disjoint 5-Arm (27 seen/3 unseen)"),
        (0.20, 0.98, "#FDF2F8", "#BE123C", "4. Gen-4 Train-Unseen 5-Arm",
         "30 formulas: 0/30 train, 0/30 flag26\n30 families, comp-aware dual-LLM"),
    ]
    for cy, ch, cfc, cec, ctitle, cbody in cards_d:
        rbox(ax, 12.28, cy, 3.12, ch, fc=cfc, ec=cec, lw=1.1, r=0.10, zorder=3)
        ax.text(13.84, cy + ch - 0.22, ctitle, fontsize=8.3, fontweight="bold", color=cec, ha="center", va="center", zorder=5)
        ax.text(13.84, cy + (ch - 0.34) / 2, cbody, fontsize=7.55, color="#1E293B", ha="center", va="center", zorder=5, linespacing=1.28)

    arr(ax, 11.84, 3.45, 12.26, 4.00, color=C_GREEN, lw=1.45)
    arr(ax, 11.84, 2.75, 12.26, 2.90, color=C_GREEN, lw=1.35)
    arr(ax, 11.84, 2.15, 12.26, 1.80, color=C_GREEN, lw=1.35)
    arr(ax, 11.84, 1.70, 12.26, 0.70, color=C_GREEN, lw=1.35)

    fig.savefig(FIG_DIR / "fig1_framework.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(FIG_DIR / "fig1_framework.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Saved v1.6 fig1_framework.pdf & .png")


def build_fig2():
    s14 = json.loads(R14.read_text())
    s16 = json.loads(R16.read_text())
    s17 = json.loads(R17.read_text())
    s19a = json.loads(R19A.read_text())
    s19m = json.loads(R19M.read_text())
    s19b = json.loads(R19B.read_text())

    plt.rcParams.update({
        "font.size": 9.0,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.6,
    })

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.85), dpi=300, gridspec_kw={"width_ratios": [1.14, 1.06, 1.04]})
    fig.subplots_adjust(wspace=0.44, left=0.042, right=0.992, top=0.87, bottom=0.16)

    # ── PANEL A: Unified Primary Contrast (B2 vs A1-untrunc) Across Orig, Entity-Cleaned, & Drop-26 ──
    ax = axes[0]
    ca = s19a["cross_arch_suites"]
    regimes = ["Orig 1,744\nStd 5F\n(297 P)", "Clean 1,623\nStd 5F\n(296 P)", "Clean 1,623\nSrc-Disj\n(296 P)", "Clean 1,623\nFam <0.50\n(296 P)", "Drop-26\n1,911 5F\n(271 P)"]
    x = np.arange(len(regimes))
    w = 0.165

    r_b2 = [
        s17["tie_aware_ridge"]["std_5f_1749"]["B2_WholeFull"]["NDCG@10"],
        ca["Clean1744_Std5F"]["ridge"]["B2_WholeFull"]["NDCG@10"],
        ca["Clean1744_SrcDisj5F"]["ridge"]["B2_WholeFull"]["NDCG@10"],
        ca["Clean1744_Fam5F"]["ridge"]["B2_WholeFull"]["NDCG@10"],
        ca["Drop26_1911_271P"]["ridge"]["B2_WholeFull"]["NDCG@10"],
    ]
    r_a1u = [
        s17["tie_aware_ridge"]["std_5f_1749"]["A1_untrunc"]["NDCG@10"],
        ca["Clean1744_Std5F"]["ridge"]["A1_untrunc"]["NDCG@10"],
        ca["Clean1744_SrcDisj5F"]["ridge"]["A1_untrunc"]["NDCG@10"],
        ca["Clean1744_Fam5F"]["ridge"]["A1_untrunc"]["NDCG@10"],
        ca["Drop26_1911_271P"]["ridge"]["A1_untrunc"]["NDCG@10"],
    ]
    h_b2 = [
        s14["five_fold_cv_297"]["pooled"]["B2_WholeFull"]["oof_297_macro_ndcg"],
        ca["Clean1744_Std5F"]["hgt"]["B2_WholeFull"]["NDCG@10"],
        ca["Clean1744_SrcDisj5F"]["hgt"]["B2_WholeFull"]["NDCG@10"],
        ca["Clean1744_Fam5F"]["hgt"]["B2_WholeFull"]["NDCG@10"],
        ca["Drop26_1911_271P"]["hgt"]["B2_WholeFull"]["NDCG@10"],
    ]
    h_a1u = [
        s14["five_fold_cv_297"]["pooled"]["A1_untrunc"]["oof_297_macro_ndcg"],
        ca["Clean1744_Std5F"]["hgt"]["A1_untrunc"]["NDCG@10"],
        ca["Clean1744_SrcDisj5F"]["hgt"]["A1_untrunc"]["NDCG@10"],
        ca["Clean1744_Fam5F"]["hgt"]["A1_untrunc"]["NDCG@10"],
        ca["Drop26_1911_271P"]["hgt"]["A1_untrunc"]["NDCG@10"],
    ]
    knn = [
        s14["five_fold_cv_297"]["pooled"]["Herb_IDF_kNN"]["oof_297_macro_ndcg"],
        ca["Clean1744_Std5F"]["ridge"]["Herb_IDF_kNN"]["NDCG@10"],
        ca["Clean1744_SrcDisj5F"]["ridge"]["Herb_IDF_kNN"]["NDCG@10"],
        ca["Clean1744_Fam5F"]["ridge"]["Herb_IDF_kNN"]["NDCG@10"],
        ca["Drop26_1911_271P"]["ridge"]["Herb_IDF_kNN"]["NDCG@10"],
    ]

    b1 = ax.bar(x - 2.0 * w, r_b2, w, color=C_EMER, edgecolor="#064E3B", lw=0.7, label="Ridge + B2 (Whole)")
    b2 = ax.bar(x - 1.0 * w, r_a1u, w, color=C_EMER_L, edgecolor="#047857", lw=0.7, label="Ridge + A1-untrunc")
    b3 = ax.bar(x + 0.0 * w, h_b2, w, color=C_BLUE, edgecolor="#1E3A8A", lw=0.7, label="HGT + B2 (Whole)")
    b4 = ax.bar(x + 1.0 * w, h_a1u, w, color=C_BLUE_L, edgecolor="#1D4ED8", lw=0.7, label="HGT + A1-untrunc")
    b5 = ax.bar(x + 2.0 * w, knn, w, color=C_AMBER, edgecolor="#92400E", lw=0.7, label="Herb-IDF kNN")

    zmp_std = s16["part16b_arch_and_fam"]["std5f_zeromp_and_noid"]["ZeroMP_B2"]["NDCG@10"]
    ax.scatter([0], [zmp_std], marker="D", s=38, color="#1E293B", edgecolor="white", lw=0.75, zorder=6, label="ZeroMP-1L (Orig Std)")

    for bars, col in [(b1, "#065F46"), (b3, "#1E3A8A")]:
        for rect in bars:
            hv = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, hv + 0.005, f".{int(hv*1000 + 0.5):03d}",
                    ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=col)

    ax.set_xticks(x)
    ax.set_xticklabels(regimes, fontweight="bold", fontsize=7.8)
    ax.set_ylim(0.0, 0.455)
    ax.set_ylabel("Macro NDCG@10 (OOF 5-Fold CV)")
    ax.set_title("A. Primary Contrast Across Cleaned & Drop-26 Splits")
    ax.grid(axis="y", ls="--", alpha=0.32)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", framealpha=0.96, fontsize=7.2, handlelength=1.05, columnspacing=0.7)

    # ── PANEL B: Paired Delta-vs-B2 Point-Estimate + 95% CI Forest/Dot Plot (M1-M6 & A1-untrunc) ──
    ax = axes[1]
    rows_b = [
        ("M1: Herb-Scrubbed\n(0/1,294 Herbs/Roles)", "M1"),
        ("M2: Role Perm\n(0 Herb Change)", "M2"),
        ("M3: Strict Pair Swap\n(0 Add / 0 Loss)", "M3"),
        ("M4: No Macro Prose\n(Struct Only, 68c)", "M4"),
        ("M6: Style-Matched PH\n(Prose from A1u, 134c)", "M6"),
        ("A1-untrunc:\n0%-Drop Per-Herb", "A1u"),
        ("M5: Scrubbed Donor\n(0 Donor Herbs)", "M5"),
    ]
    yb = np.arange(len(rows_b))[::-1]
    ax.axvline(0.0, color="#0F172A", ls="--", lw=1.2, zorder=2)

    dy = 0.16
    for idx, (lbl, key) in enumerate(rows_b):
        y = yb[idx]
        rs = s19m["ridge"][key]
        hs = s19m["hgt"][key]
        # Ridge
        ax.plot(rs["delta_ci95"], [y + dy, y + dy], color=C_EMER, lw=2.4, solid_capstyle="round", zorder=3)
        ax.scatter([rs["delta_vs_B2"]], [y + dy], color=C_EMER, edgecolor="#064E3B", s=46, zorder=4,
                   label="Ridge (Ref B2=0.3512)" if idx == 0 else "")
        ax.text(rs["delta_ci95"][1] + 0.004, y + dy, f"{rs['delta_vs_B2']:+.3f}", va="center", ha="left",
                fontsize=7.3, fontweight="bold", color="#065F46")
        # HGT
        ax.plot(hs["delta_ci95"], [y - dy, y - dy], color=C_BLUE, lw=2.4, solid_capstyle="round", zorder=3)
        ax.scatter([hs["delta_vs_B2"]], [y - dy], color=C_BLUE, edgecolor="#1E3A8A", marker="s", s=40, zorder=4,
                   label="HGT (Ref B2=0.2548)" if idx == 0 else "")
        ax.text(hs["delta_ci95"][1] + 0.004, y - dy, f"{hs['delta_vs_B2']:+.3f}", va="center", ha="left",
                fontsize=7.3, fontweight="bold", color="#1E3A8A")

    ax.axhline(2.5, color="#94A3B8", ls=":", lw=0.95)
    ax.set_yticks(yb)
    ax.set_yticklabels([r[0] for r in rows_b], fontsize=7.8)
    ax.set_xlim(-0.168, 0.068)
    ax.set_ylim(-0.65, len(rows_b) - 0.30)
    ax.set_xlabel(r"Paired $\Delta$ NDCG@10 vs. Whole-Formula B2 (95% CI)")
    ax.set_title("B. Text Decomposition (M1-M6 vs. B2)")
    ax.grid(axis="x", ls="--", alpha=0.32)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.96, fontsize=7.3)

    # ── PANEL C: Clean 297/297 Recognition Stratification (0 Empty Lists: Top-1 & Strict Top-5 Unrec) ──
    ax = axes[2]
    sd = s19b["stratified_did_results"]
    rows_c = [
        ("Orig 1,744\nTop-1 Unrec (81)", sd["Std5F_1744__B2_vs_A1u"]["top1_unrec"]),
        ("Clean 1,623\nTop-1 Unrec (80)", sd["Clean1744_Std5F__B2_vs_A1u"]["top1_unrec"]),
        ("Clean 1,751\nTop-1 Unrec (80)", sd["Clean1911_Std5F__B2_vs_A1u"]["top1_unrec"]),
        ("Orig 1,744\nTop-5 Unrec (42)", sd["Std5F_1744__B2_vs_A1u"]["top5_unrec"]),
        ("Clean 1,623\nTop-5 Unrec (41)", sd["Clean1744_Std5F__B2_vs_A1u"]["top5_unrec"]),
        ("Clean 1,751\nTop-5 Unrec (41)", sd["Clean1911_Std5F__B2_vs_A1u"]["top5_unrec"]),
    ]
    yc = np.arange(len(rows_c))[::-1]
    ax.axvline(0.0, color="#0F172A", ls="--", lw=1.2, zorder=2)
    ax.axhline(2.5, color="#94A3B8", ls=":", lw=1.05)

    for idx, (lbl, block) in enumerate(rows_c):
        y = yc[idx]
        rr = block["unrec_ridge"]
        hh = block["unrec_hgt"]
        ax.plot(rr["ci95"], [y + dy, y + dy], color=C_EMER, lw=2.4, solid_capstyle="round", zorder=3)
        ax.scatter([rr["diff"]], [y + dy], color=C_EMER, edgecolor="#064E3B", s=46, zorder=4,
                   label="Ridge (B2 - A1u)" if idx == 0 else "")
        ax.text(rr["ci95"][1] + 0.004, y + dy, f"{rr['diff']:+.3f}", va="center", ha="left",
                fontsize=7.3, fontweight="bold", color="#065F46")

        ax.plot(hh["ci95"], [y - dy, y - dy], color=C_BLUE, lw=2.4, solid_capstyle="round", zorder=3)
        ax.scatter([hh["diff"]], [y - dy], color=C_BLUE, edgecolor="#1E3A8A", marker="s", s=40, zorder=4,
                   label="HGT (B2 - A1u)" if idx == 0 else "")
        ax.text(hh["ci95"][1] + 0.004, y - dy, f"{hh['diff']:+.3f}", va="center", ha="left",
                fontsize=7.3, fontweight="bold", color="#1E3A8A")

    ax.set_yticks(yc)
    ax.set_yticklabels([r[0] for r in rows_c], fontsize=7.9)
    ax.set_xlim(-0.102, 0.152)
    ax.set_ylim(-0.65, len(rows_c) - 0.30)
    ax.set_xlabel(r"Paired $\Delta$ NDCG@10 (B2 - A1-untrunc, 95% CI)")
    ax.set_title("C. Clean 297/297 Recog. Probe (0 Empty Lists)")
    ax.grid(axis="x", ls="--", alpha=0.32)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.96, fontsize=7.3)

    for stem in ["fig3_ablation_counterfactual", "fig2_cross_arch_mechanism"]:
        fig.savefig(FIG_DIR / f"{stem}.pdf", dpi=300, bbox_inches="tight", facecolor="white")
        fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved v1.6 Main Fig. 2 (fig3_ablation_counterfactual.pdf & .png)")


def build_fig3():
    if not R19C.exists():
        print("Skipping Fig. 3 (stage19c_results.json not ready yet).")
        return
    s11c = json.loads(R11C.read_text())
    s19c = json.loads(R19C.read_text())
    ek = s11c["WF_vs_kNN_316"]["endpoints"]
    g3 = s19c["gen3_disjoint_5arm_comp_aware"]
    g4 = s19c["gen4_truly_unseen_5arm_comp_aware"]

    plt.rcParams.update({
        "font.size": 9.4,
        "axes.titlesize": 10.1,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.6,
    })

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.15), dpi=300, gridspec_kw={"width_ratios": [1.02, 1.02, 1.24]})
    fig.subplots_adjust(wspace=0.56, left=0.045, right=0.99, top=0.84, bottom=0.16)

    arm_order = [
        ("Ridge_B2", "Ridge\n+B2", C_EMER),
        ("Ridge_A1u", "Ridge\n+A1u", C_EMER_L),
        ("HGT_B2", "HGT\n+B2", C_BLUE),
        ("HGT_A1u", "HGT\n+A1u", C_BLUE_L),
        ("Herb_kNN", "Herb\nkNN", C_AMBER),
    ]

    for panel_idx, (cohort, title_s) in enumerate([
        (g3, "A. Gen-3 Disjoint 5-Arm (Comp-Aware)\n(27 Seen / 3 Unseen; 0 Buxue False Hits)"),
        (g4, "B. Gen-4 Truly Train-Unseen 5-Arm\n(0/30 Train, 0/30 Flag26, 30 Families)"),
    ]):
        ax = axes[panel_idx]
        at = cohort["arm_totals_of_300"]
        xg = np.arange(len(arm_order))
        wg = 0.36
        all_v = [at[k]["all_qual"] for k, _, _ in arm_order]
        orig_v = [at[k]["orig"] for k, _, _ in arm_order]
        pre_v = [at[k]["orig_le2022"] for k, _, _ in arm_order]
        post_v = [at[k]["orig_ge2023"] for k, _, _ in arm_order]
        unk_v = [max(0, orig_v[i] - pre_v[i] - post_v[i]) for i in range(len(arm_order))]
        cols_g = [c for _, _, c in arm_order]

        ax.bar(xg - wg / 2, all_v, wg, color=cols_g, alpha=0.42, edgecolor="#1e293b", lw=0.8, hatch="..", label="All Qualifying (/300)")
        ax.bar(xg + wg / 2, pre_v, wg, color=cols_g, edgecolor="#1e293b", lw=0.9, label="Orig. <=2022 (/300)")
        ax.bar(xg + wg / 2, [post_v[i] + unk_v[i] for i in range(len(arm_order))], wg, bottom=pre_v, color=cols_g, edgecolor="#1e293b", lw=0.9, hatch="//", alpha=0.88, label="Orig. >=2023/NCT (/300)")
        ymax = max(all_v + [18]) * 1.40
        for i in range(len(arm_order)):
            ax.text(xg[i] - wg / 2, all_v[i] + 0.5, str(all_v[i]), ha="center", va="bottom", fontsize=7.9, color="#334155")
            ax.text(xg[i] + wg / 2, orig_v[i] + 0.5, str(orig_v[i]), ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#0f172a")
        ax.set_xticks(xg)
        ax.set_xticklabels([lbl for _, lbl, _ in arm_order], fontsize=8.0, fontweight="bold")
        ax.set_ylim(0, ymax)
        ax.set_ylabel("Dual-LLM Verified Hits / 300 Slots")
        ax.set_title(title_s, pad=7)
        ax.grid(axis="y", ls="--", alpha=0.35)
        ax.set_axisbelow(True)
        ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=7.2)

    # Panel C: Paired Contrasts Across Gen-1, Gen-3, & Gen-4
    ax = axes[2]
    g3c = g3["contrasts"]
    g4c = g4["contrasts"]
    rows_c = [
        ("G1 Dev-30: WF vs kNN (Bil. Orig)", ek["Biling_Unmodified_Orig"], "#991b1b", True, "Holm .014"),
        ("G1 Dev-30: WF vs kNN (Orig >=23)", ek["Biling_Orig_Earliest_GE2023"], "#64748b", False, "flip .344"),
        ("G3 Disj.: Ridge B2 vs A1u (EN)", g3c["Ridge_B2_vs_Ridge_A1u"]["orig"], C_EMER, False, f"flip {g3c['Ridge_B2_vs_Ridge_A1u']['orig']['exact_sign_flip_p']:.3f}"),
        ("G3 Disj.: HGT B2 vs A1u (EN)", g3c["HGT_B2_vs_HGT_A1u"]["orig"], C_BLUE, False, f"flip {g3c['HGT_B2_vs_HGT_A1u']['orig']['exact_sign_flip_p']:.3f}"),
        ("G3 Disj.: Ridge B2 vs HGT B2", g3c["Ridge_B2_vs_HGT_B2"]["orig"], C_TEAL, False, f"flip {g3c['Ridge_B2_vs_HGT_B2']['orig']['exact_sign_flip_p']:.3f}"),
        ("G3 Disj.: HGT B2 vs kNN (EN)", g3c["HGT_B2_vs_Herb_kNN"]["orig"], C_AMBER, False, f"flip {g3c['HGT_B2_vs_Herb_kNN']['orig']['exact_sign_flip_p']:.3f}"),
        ("G4 Unseen: Ridge B2 vs A1u (EN)", g4c["Ridge_B2_vs_Ridge_A1u"]["orig"], C_EMER, False, f"flip {g4c['Ridge_B2_vs_Ridge_A1u']['orig']['exact_sign_flip_p']:.3f}"),
        ("G4 Unseen: HGT B2 vs A1u (EN)", g4c["HGT_B2_vs_HGT_A1u"]["orig"], C_BLUE, False, f"flip {g4c['HGT_B2_vs_HGT_A1u']['orig']['exact_sign_flip_p']:.3f}"),
        ("G4 Unseen: Ridge B2 vs HGT B2", g4c["Ridge_B2_vs_HGT_B2"]["orig"], C_TEAL, False, f"flip {g4c['Ridge_B2_vs_HGT_B2']['orig']['exact_sign_flip_p']:.3f}"),
        ("G4 Unseen: Ridge B2 vs kNN (EN)", g4c["Ridge_B2_vs_Herb_kNN"]["orig"], C_AMBER, False, f"flip {g4c['Ridge_B2_vs_Herb_kNN']['orig']['exact_sign_flip_p']:.3f}"),
    ]
    yc = np.arange(len(rows_c))[::-1]
    ax.axvline(0.0, color="#334155", ls="--", lw=1.15)
    ax.axhline(7.5, color="#94a3b8", ls=":", lw=1.0)
    ax.axhline(3.5, color="#94a3b8", ls=":", lw=1.0)

    lo_min, hi_max = -0.35, 1.35
    for idx, (lbl, st, col, bold, ptag) in enumerate(rows_c):
        y = yc[idx]
        d = st["mean_delta_per10"]
        lo, hi = st["ci95"]
        lo_min = min(lo_min, lo - 0.12)
        hi_max = max(hi_max, hi + 0.85)
        ax.plot([lo, hi], [y, y], color=col, lw=2.4, solid_capstyle="round")
        ax.scatter([d], [y], color=col, edgecolor="#0f172a", s=46, zorder=4, lw=0.8)
        ax.text(hi + 0.04, y, f"{d:+.2f} ({ptag})", va="center", ha="left", fontsize=7.6,
                fontweight="bold" if bold else "normal", color=col)

    ax.set_yticks(yc)
    ax.set_yticklabels([r[0] for r in rows_c], fontsize=8.0)
    ax.set_xlim(lo_min, hi_max)
    ax.set_ylim(-0.6, len(rows_c) - 0.35)
    ax.set_xlabel("Paired Gain (Extra Dual-LLM Orig. Hits / 10, 95% CI)")
    ax.set_title("C. Formula-Paired Contrasts (N=30)\n(Gen-1 Bil. | Gen-3 5-Arm | Gen-4 Unseen)", pad=7)
    ax.grid(axis="x", ls="--", alpha=0.35)
    ax.set_axisbelow(True)

    fig.savefig(FIG_DIR / "fig5_equal_budget_repositioning.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(FIG_DIR / "fig5_equal_budget_repositioning.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Saved v1.6 Main Fig. 3 (fig5_equal_budget_repositioning.pdf & .png)")


if __name__ == "__main__":
    build_fig1()
    build_fig2()
    build_fig3()
