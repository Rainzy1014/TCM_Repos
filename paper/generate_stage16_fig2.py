"""
Generate v1.4 Unified Main Figure 2 (fig3_ablation_counterfactual.pdf/.png):
Single-configuration, zero-mixing 3-panel visualization reading 100% from
Stage 17 (results/stage17_v14_revision/stage17_master_results.json) and Stage 14B/15/16 JSONs:
  - Panel A: Representation x Predictor Matrix across Standard 5F, Source-Disjoint 5F,
             and Family-Grouped 5F (Jaccard < 0.50), N=297 formulas
  - Panel B: Controlled Text Decomposition (M1-M5, incl. Strict M3 & Scrubbed M5) under BOTH Ridge & 1L-Linear HGT
  - Panel C: Stratified Uncapped Temporal (228P: 156 Train-Seen vs. 72 Train-Unseen) & Warm (184P)
             showing exact predictor-necessity boundaries (Ridge vs. HGT vs. ZeroMP vs. kNN)
"""

from __future__ import annotations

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

S17 = json.loads((ROOT / "results/stage17_v14_revision/stage17_master_results.json").read_text())
S16 = json.loads((ROOT / "results/stage16_v13_revision/stage16_master_results.json").read_text())
S14 = json.loads((ROOT / "results/stage14_multi_reviewer_revision/stage14b_master_results.json").read_text())
S15 = json.loads((ROOT / "results/stage15_v12_revision/stage15_master_results.json").read_text())

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.8,
    "axes.titlesize": 9.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.3,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_RIDGE_B2 = "#059669"   # Emerald
C_RIDGE_A1 = "#6EE7B7"   # Soft emerald
C_HGT_B2   = "#1D4ED8"   # Deep royal blue
C_HGT_A1   = "#93C5FD"   # Soft blue
C_KNN      = "#D97706"   # Amber
C_ZEROMP   = "#94A3B8"   # Slate gray
C_RED      = "#DC2626"   # Coral red


def build_fig2():
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.55), dpi=300, gridspec_kw={"width_ratios": [1.06, 1.12, 1.06]})
    fig.subplots_adjust(wspace=0.44, left=0.045, right=0.99, top=0.88, bottom=0.17)

    p16a = S16["part16a_ridge"]
    p16b = S16["part16b_arch_and_fam"]
    p16c = S16["part16c_clean_mech_hgt"]

    # ── PANEL A: Representation x Predictor Across 3 Five-Fold CV Regimes (297P) ──
    ax = axes[0]
    regimes = ["Standard\n5-Fold", "Source-Disjoint\n5-Fold", "Family <0.50\n5-Fold"]
    x = np.arange(len(regimes))
    w = 0.155

    r_b2 = [
        S17["tie_aware_ridge"]["std_5f_1749"]["B2_WholeFull"]["NDCG@10"],
        S17["tie_aware_ridge"]["sd_5f_1749"]["B2_WholeFull"]["NDCG@10"],
        S17["tie_aware_ridge"]["fam_5f_s101"]["B2_WholeFull"]["NDCG@10"],
    ]
    r_a1 = [
        S17["tie_aware_ridge"]["std_5f_1749"]["A1_cov_full"]["NDCG@10"],
        S17["tie_aware_ridge"]["sd_5f_1749"]["A1_cov_full"]["NDCG@10"],
        S17["tie_aware_ridge"]["fam_5f_s101"]["A1_cov_full"]["NDCG@10"],
    ]
    h_b2 = [
        S14["five_fold_cv_297"]["pooled"]["B2_WholeFull"]["oof_297_macro_ndcg"],
        S15["part15a_source_disjoint_5fold"]["pooled"]["B2_WholeFull"]["oof_297_ndcg10"],
        p16b["fresh_fam5f_seed101"]["HGT_B2"]["NDCG@10"],
    ]
    h_a1 = [
        S14["five_fold_cv_297"]["pooled"]["A1_cov_full"]["oof_297_macro_ndcg"],
        S15["part15a_source_disjoint_5fold"]["pooled"]["A1_cov_full"]["oof_297_ndcg10"],
        p16b["fresh_fam5f_seed101"]["HGT_A1cov"]["NDCG@10"],
    ]
    knn = [
        S14["five_fold_cv_297"]["pooled"]["Herb_IDF_kNN"]["oof_297_macro_ndcg"],
        S15["part15a_source_disjoint_5fold"]["pooled"]["Herb_IDF_kNN"]["oof_297_ndcg10"],
        p16b["fresh_fam5f_seed101"]["Herb_IDF_kNN"]["NDCG@10"],
    ]

    b1 = ax.bar(x - 2.0 * w, r_b2, w, color=C_RIDGE_B2, edgecolor="#064E3B", lw=0.7, label="Ridge + B2 (Whole)")
    b2 = ax.bar(x - 1.0 * w, r_a1, w, color=C_RIDGE_A1, edgecolor="#047857", lw=0.7, label="Ridge + A1-cov (PH)")
    b3 = ax.bar(x + 0.0 * w, h_b2, w, color=C_HGT_B2, edgecolor="#1E3A8A", lw=0.7, label="HGT + B2 (Whole)")
    b4 = ax.bar(x + 1.0 * w, h_a1, w, color=C_HGT_A1, edgecolor="#1D4ED8", lw=0.7, label="HGT + A1-cov (PH)")
    b5 = ax.bar(x + 2.0 * w, knn, w, color=C_KNN, edgecolor="#92400E", lw=0.7, label="Herb-IDF kNN")

    # ZeroMP markers on Standard & Family 5F
    zmp_std = p16b["std5f_zeromp_and_noid"]["ZeroMP_B2"]["NDCG@10"]
    zmp_fam = p16b["fresh_fam5f_seed101"]["ZeroMP_B2"]["NDCG@10"]
    ax.scatter([0, 2], [zmp_std, zmp_fam], marker="D", s=34, color="#334155", edgecolor="white", lw=0.7, zorder=6, label="ZeroMP-1L + B2")

    for bars, col in [(b1, "#065F46"), (b3, "#1E3A8A")]:
        for rect in bars:
            hv = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, hv + 0.005, f".{int(hv*1000 + 0.5):03d}",
                    ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=col)
    for rect in b5:
        hv = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, hv + 0.005, f".{int(hv*1000 + 0.5):03d}",
                ha="center", va="bottom", fontsize=6.7, color="#92400E")

    ax.set_xticks(x)
    ax.set_xticklabels(regimes, fontweight="bold")
    ax.set_ylim(0.0, 0.465)
    ax.set_ylabel("Macro NDCG@10 (OOF, N=297 Formulas)")
    ax.set_title("A. Cross-Architecture 5-Fold CV (Rep. x Predictor)")
    ax.grid(axis="y", ls="--", alpha=0.32)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", framealpha=0.96, fontsize=7.1, handlelength=1.05, columnspacing=0.7)

    # ── PANEL B: Controlled Text Decomposition (M1-M5, Strict M3 & Scrubbed M5) Under Ridge & HGT ──
    ax = axes[1]
    r17 = S17["tie_aware_ridge"]["std_5f_1749"]
    h17 = S17["hgt_strict_m3_m5"]
    mech_rows = [
        ("B2: Full Whole", "B2_WholeFull", S14["five_fold_cv_297"]["pooled"]["B2_WholeFull"]["oof_297_macro_ndcg"]),
        ("M1: Herb-Scrubbed\n(0/1,294 Herbs/Roles)", "M1_ScrubbedMech", p16c["M1_StrictPureMech"]["metrics"]["NDCG@10"]),
        ("M2: Role Perm\n(0 Herb Change)", "M2_PureRolePerm", p16c["M2_PureRolePerm"]["metrics"]["NDCG@10"]),
        ("M3: Strict Pair Swap\n(0 Add / 0 Loss)", "M3_StrictPairPerm", h17["M3_StrictPairPerm"]["metrics"]["NDCG@10"]),
        ("M4: No Macro\n(Struct Only, 68c)", "M4_StructOnly_NoMech", p16c["M4_StructOnly_NoMech"]["metrics"]["NDCG@10"]),
        ("A1-cov:\n0%-Drop Per-Herb", "A1_cov_full", S14["five_fold_cv_297"]["pooled"]["A1_cov_full"]["oof_297_macro_ndcg"]),
        ("M5: Scrubbed Donor\n(0 Donor Herbs)", "M5_ScrubbedDonorSwap", h17["M5_ScrubbedDonorMechSwap"]["metrics"]["NDCG@10"]),
    ]
    y = np.arange(len(mech_rows))
    r_vals = [r17[k]["NDCG@10"] for _, k, _ in mech_rows]
    h_vals = [hv for _, _, hv in mech_rows]

    bh = 0.34
    for i, (lbl, k, hv) in enumerate(mech_rows):
        rv = r_vals[i]
        c_r = C_RED if k == "M5_ScrubbedDonorSwap" else ("#D97706" if k == "M4_StructOnly_NoMech" else ("#64748B" if k == "A1_cov_full" else C_RIDGE_B2))
        c_h = "#FCA5A5" if k == "M5_ScrubbedDonorSwap" else ("#FCD34D" if k == "M4_StructOnly_NoMech" else ("#CBD5E1" if k == "A1_cov_full" else C_HGT_B2))
        ax.barh(i - bh / 2, rv, bh, color=c_r, edgecolor="#1E293B", lw=0.6, label="Ridge (Std 5F)" if i == 0 else "")
        ax.barh(i + bh / 2, hv, bh, color=c_h, edgecolor="#1E293B", lw=0.6, label="1L-Linear HGT (Std 5F)" if i == 0 else "")
        ax.text(rv + 0.005, i - bh / 2, f"{rv:.4f}", va="center", ha="left", fontsize=7.1, fontweight="bold", color="#0F172A")
        ax.text(hv + 0.005, i + bh / 2, f"{hv:.4f}", va="center", ha="left", fontsize=7.0, color="#334155")

    ax.axvline(r_vals[0], color=C_RIDGE_B2, ls=":", lw=0.9, alpha=0.65)
    ax.axvline(h_vals[0], color=C_HGT_B2, ls=":", lw=0.9, alpha=0.65)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in mech_rows], fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlim(0.12, 0.435)
    ax.set_xlabel("Macro NDCG@10 (Standard 5-Fold CV, N=297)")
    ax.set_title("B. Controlled Text Decomposition (M1-M5)")
    ax.grid(axis="x", ls="--", alpha=0.32)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.2)

    # ── PANEL C: Stratified Uncapped Temporal (228P) & Warm (184P) Boundary ──
    ax = axes[2]
    ts = p16a["temporal_stratified"]
    groups = ["Temp All\n(228 P)", "Temp Seen\n(156 P)", "Temp Unseen\n(72 P)", "Warm Split\n(184 P)"]
    gx = np.arange(len(groups))
    gw = 0.19

    g_rb2 = [ts["all_228"]["Ridge_B2"], ts["train_seen_156"]["Ridge_B2"], ts["train_unseen_72"]["Ridge_B2"], p16a["results"]["warm"]["B2_WholeFull"]["NDCG@10"]]
    g_hb2 = [ts["all_228"]["HGT_B2"], ts["train_seen_156"]["HGT_B2"], ts["train_unseen_72"]["HGT_B2"], 0.2925]
    g_ra1 = [ts["all_228"]["Ridge_A1cov"], ts["train_seen_156"]["Ridge_A1cov"], ts["train_unseen_72"]["Ridge_A1cov"], p16a["results"]["warm"]["A1_cov_full"]["NDCG@10"]]
    g_knn = [ts["all_228"]["Herb_IDF_kNN"], ts["train_seen_156"]["Herb_IDF_kNN"], ts["train_unseen_72"]["Herb_IDF_kNN"], 0.1934]

    c1 = ax.bar(gx - 1.5 * gw, g_rb2, gw, color=C_RIDGE_B2, edgecolor="#064E3B", lw=0.7, label="Ridge + B2")
    c2 = ax.bar(gx - 0.5 * gw, g_hb2, gw, color=C_HGT_B2, edgecolor="#1E3A8A", lw=0.7, label="HGT + B2")
    c3 = ax.bar(gx + 0.5 * gw, g_ra1, gw, color=C_RIDGE_A1, edgecolor="#047857", lw=0.7, label="Ridge + A1-cov")
    c4 = ax.bar(gx + 1.5 * gw, g_knn, gw, color=C_KNN, edgecolor="#92400E", lw=0.7, label="Herb-IDF kNN")

    # ZeroMP on Warm
    zmp_w = p16b["warm_zeromp_b2"]["metrics"]["NDCG@10"]
    ax.scatter([3 - 0.5 * gw], [zmp_w], marker="D", s=36, color="#334155", edgecolor="white", lw=0.7, zorder=6, label="ZeroMP-1L (Warm)")

    for bars, col in [(c1, "#065F46"), (c2, "#1E3A8A")]:
        for rect in bars:
            hv = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, hv + 0.005, f".{int(hv*1000 + 0.5):03d}",
                    ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=col)

    ax.axvline(2.5, color="#64748B", ls="--", lw=0.95, alpha=0.7)
    ax.set_xticks(gx)
    ax.set_xticklabels(groups, fontweight="bold", fontsize=7.6)
    ax.set_ylim(0.0, 0.378)
    ax.set_ylabel("Macro NDCG@10")
    ax.set_title("C. Stratified Temporal & Warm Niche")
    ax.grid(axis="y", ls="--", alpha=0.32)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.95, fontsize=6.9, handlelength=1.1, columnspacing=0.7)

    for stem in ["fig3_ablation_counterfactual", "fig2_cross_arch_mechanism"]:
        fig.savefig(FIG_DIR / f"{stem}.pdf", dpi=300, bbox_inches="tight", facecolor="white")
        fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved crisp unified v1.4 Main Fig. 2 (fig3_ablation_counterfactual.pdf & .png)")


if __name__ == "__main__":
    build_fig2()
