"""
Regenerate Supplementary Fig. S3 (figS3_drylab_validation.pdf/.png) with 100% Stage 12A
de-contaminated paired N=20 STRING v12 proximity and matched-statistic Reactome controls
(ZERO outdated Z=-7.22 or old Reactome p=1.91e-06 values!).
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
S12A = json.loads((ROOT / "results/stage12_round2_revision/stage12a_round2_master_reconciliation.json").read_text())
S3 = json.loads((ROOT / "results/stage3_drylab_validation.json").read_text())

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.4,
    "axes.titlesize": 9.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def build_figS3():
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 6.1), dpi=300)
    fig.subplots_adjust(hspace=0.34, wspace=0.25)

    # ── Panel A: Strictly Feature-Decontaminated No-PPI-Clean Paired N=20 STRING v12 ──
    ax = axes[0, 0]
    ppi = S12A["drylab_paired_and_matched_stat"]["NoPPI_Clean_STRING_v12_Paired"]
    rows = ppi["matched_pairs_20"]
    z_top = np.array([r["z_top"] for r in rows])
    z_ctrl = np.array([r["z_ctrl"] for r in rows])
    order = np.argsort(z_top)
    y = np.arange(len(rows))

    for rank_i, idx in enumerate(order):
        zt, zc = z_top[idx], z_ctrl[idx]
        col = "#C84B31" if zt < zc else "#64748B"
        ax.plot([zt, zc], [rank_i, rank_i], color=col, lw=1.35, alpha=0.65, zorder=2)
    ax.scatter(z_top[order], y, color="#C84B31", s=34, edgecolor="#0F172A", lw=0.5, label=f"Top-20 Novel Pred. (Mean Z={ppi['top20_mean_Z']:.2f})", zorder=4)
    ax.scatter(z_ctrl[order], y, color="#64748B", s=30, marker="s", edgecolor="#0F172A", lw=0.5, label=f"Matched Bottom-Half Ctrl (Mean Z={ppi['ctrl20_mean_Z']:.2f})", zorder=3)
    ax.axvline(ppi["top20_mean_Z"], color="#C84B31", ls="--", lw=1.0, alpha=0.85)
    ax.axvline(ppi["ctrl20_mean_Z"], color="#64748B", ls=":", lw=1.0, alpha=0.85)
    ax.axvline(-2.0, color="#1E3A8A", ls="-.", lw=0.9, alpha=0.6, label="Z = -2.0 ref.")
    ax.set_yticks([0, 4, 9, 14, 19])
    ax.set_yticklabels(["F#1", "F#5", "F#10", "F#15", "F#20"], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(-12.8, 1.5)
    ax.set_xlabel("STRING v12 PPI Proximity Z-score (No-PPI-Clean, more neg. = closer)")
    ax.set_ylabel("20 Matched Formulas (Sorted)")
    ax.set_title("A. De-Contaminated No-PPI-Clean STRING v12 (Paired N=20)")
    ax.grid(axis="x", ls="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(fontsize=6.6, loc="lower left", frameon=True, facecolor="white")
    ax.text(
        -9.15, 10.6,
        f"15/20 closer than ctrl (ΔZ = {ppi['paired_mean_delta_Z']:.2f})\n"
        f"Formula-paired flip p = {ppi['paired_sign_flip_p_two_sided']:.4f}\n"
        f"7 unique top dis. (16/20 top-3):\n"
        f"Dis.-clust. flip p = 0.031 / 0.047",
        fontsize=6.1, fontweight="bold", color="#7C2D12", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.26", fc="#FFF7ED", ec="#EA580C", lw=0.8),
    )

    # ── Panel B: Matched-Statistic Reactome Control (With vs Without Reactome Text) ──
    ax = axes[0, 1]
    rm = S12A["drylab_paired_and_matched_stat"]["Reactome_Matched_Interface_Hypergeom"]
    rw = rm["With_Reactome_Text"]
    rn = rm["No_Reactome_Text"]
    groups = ["With-Reactome-Text\n(Full Disease Prompt)", "No-Reactome-Text\n(Pathway Names Stripped)"]
    x = np.arange(len(groups))
    w = 0.30
    top_means = [rw["top20_mean_neglogFDR"], rn["top20_mean_neglogFDR"]]
    ctrl_means = [rw["ctrl20_mean_neglogFDR"], rn["ctrl20_mean_neglogFDR"]]
    b1 = ax.bar(x - w / 2, top_means, w, color="#2563EB", edgecolor="#0F172A", lw=0.7, label="Top-20 Novel Predictions")
    b2 = ax.bar(x + w / 2, ctrl_means, w, color="#94A3B8", edgecolor="#0F172A", lw=0.7, hatch="//", label="Matched Bottom-Half Control")

    # Overlay paired jittered points
    rng = np.random.default_rng(7)
    for gi, rd in enumerate([rw, rn]):
        jit = rng.uniform(-0.07, 0.07, len(rd["top20_neglog_vals"]))
        ax.scatter(np.full(20, x[gi] - w / 2) + jit, rd["top20_neglog_vals"], color="#1E3A8A", s=16, alpha=0.55, zorder=5)
        ax.scatter(np.full(20, x[gi] + w / 2) + jit, rd["ctrl20_neglog_vals"], color="#334155", s=16, alpha=0.55, zorder=5)

    for bar, v in zip(list(b1) + list(b2), top_means + ctrl_means):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    ax.text(0, 2.75, f"Δ={rw['delta_mean_neglogFDR']:+.2f} ({rw['n_top_gt_ctrl']}/20)\n2s flip p={rw['paired_sign_flip_p_2s']:.3f}\nWilc p={rw['paired_wilcoxon_p_2s']:.3f}",
            ha="center", va="center", fontsize=6.6, color="#1E3A8A",
            bbox=dict(boxstyle="round,pad=0.22", fc="#EFF6FF", ec="#3B82F6", lw=0.75))
    ax.text(1, 2.75, f"Δ={rn['delta_mean_neglogFDR']:+.2f} ({rn['n_top_gt_ctrl']}/20)\n2s flip p={rn['paired_sign_flip_p_2s']:.3f}\nWilc p={rn['paired_wilcoxon_p_2s']:.3f}",
            ha="center", va="center", fontsize=6.6, color="#334155",
            bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec="#64748B", lw=0.75))

    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=7.8)
    ax.set_ylim(0, 3.45)
    ax.set_ylabel("Mean Top-5 -log10(BH-FDR)\n(1-Hop Interface, 2,840 Reactome)")
    ax.set_title("B. Matched-Statistic Reactome Control (Inconclusive)")
    ax.grid(axis="y", ls="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(fontsize=6.9, loc="upper center", ncol=2, frameon=True, facecolor="white")

    # ── Panel C: Scoped AutoDock Vina 1.2.7 Scores + Redocking + Decoy Mean ──
    ax = axes[1, 0]
    valid_docks = sorted(S3["molecular_docking_and_admet"], key=lambda x: x["vina_affinity_kcal_mol"])
    holdout_d = [d for d in valid_docks if d["ingredient"] != "Ephedrine"]
    ctrl_d = [d for d in valid_docks if d["ingredient"] == "Ephedrine"]
    ordered_d = holdout_d + ctrl_d
    y_d = np.arange(len(ordered_d))
    affs = [d["vina_affinity_kcal_mol"] for d in ordered_d]
    d_lbls = [
        (f"[Pre-2021 Ctrl] {d['ingredient']} <-> {d['target_gene']} ({d['pdb_id']})"
         if d["ingredient"] == "Ephedrine"
         else f"{d['ingredient']} <-> {d['target_gene']} (PDB:{d['pdb_id']})")
        for d in ordered_d
    ]
    bar_cols = [
        "#64748B" if d["ingredient"] == "Ephedrine" else ("#C84B31" if d["vina_affinity_kcal_mol"] <= -7.0 else "#E68A2E")
        for d in ordered_d
    ]
    ax.barh(y_d, [-a for a in affs], color=bar_cols, alpha=0.88, edgecolor="black", lw=0.5, zorder=3)
    ax.axhline(len(holdout_d) - 0.5, color="#475569", linestyle=":", lw=1.0, zorder=2)
    ax.axvline(3.80, color="#64748B", linestyle="-.", lw=1.1, zorder=2, label="Small-Molecule Decoy Mean (-3.80)")
    ax.axvline(7.0, color="navy", linestyle="--", lw=1.1, zorder=2, label="Favorable Score Ref. (-7.0 kcal/mol)")
    ax.set_yticks(y_d)
    ax.set_yticklabels(d_lbls, fontsize=7.4)
    ax.invert_yaxis()
    for i, a in enumerate(affs):
        ax.text(
            -a + 0.14, i, f"{a:.2f}", va="center", fontsize=7.3,
            fontweight="bold" if a <= -7.0 else "normal", zorder=6,
            bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.88),
        )
    ax.text(10.6, 3.35, "Native Ligand Redock:\n5IKR (ID8): 0.78 A\n2PRG (BRL): 1.82 A",
            fontsize=6.3, fontweight="bold", color="#065F46", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.22", fc="#ECFDF5", ec="#059669", lw=0.75))
    ax.set_xlim(0, 13.6)
    ax.set_xlabel("AutoDock Vina 1.2.7 Docking Score (-kcal/mol, Single-Compound Only)")
    ax.set_title("C. Scoped Docking Scores, Redocking & Decoys")
    ax.grid(axis="x", ls="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(fontsize=6.4, loc="lower right")

    # ── Panel D: RDKit Predicted ADMET / BOILED-Egg Space ──
    ax = axes[1, 1]
    seen_ing = {}
    for d in S3["molecular_docking_and_admet"]:
        if d["ingredient"] not in seen_ing and d["admet"]:
            seen_ing[d["ingredient"]] = d["admet"]
    offsets = {
        "Berberine": (-12, 0.16), "Wogonin": (-34, -0.38), "Baicalein": (5, 0.16),
        "Kaempferol": (-20, -0.50), "Quercetin": (6, -0.36), "Ephedrine": (6, 0.08), "Baicalin": (-38, 0.25),
    }
    for nm, ad in seen_ing.items():
        col = "#2E7D32" if ad["BBB_Permeant"] == "Yes" else "#3B6998"
        ax.scatter(ad["TPSA"], ad["LogP"], s=ad["QED"] * 260 + 55, c=col, alpha=0.88, edgecolors="black", lw=0.7, zorder=3)
        dx, dy = offsets.get(nm, (4, 0.08))
        ax.annotate(f"{nm}\n(QED={ad['QED']})", (ad["TPSA"] + dx, ad["LogP"] + dy), fontsize=7.3)
    ax.axvline(79.0, color="#2E7D32", linestyle="--", lw=1.1, label="Pred. BBB Region (TPSA <= 79 A^2)")
    ax.axvline(131.6, color="#3B6998", linestyle=":", lw=1.1, label="Pred. High GI (TPSA <= 131.6 A^2)")
    ax.set_xlim(18, 212)
    ax.set_ylim(-0.15, 3.68)
    ax.set_xlabel("Topological Polar Surface Area (TPSA, A^2)")
    ax.set_ylabel("Crippen LogP")
    ax.set_title("D. RDKit ADMET Space (Simplified TPSA Rules; Size=QED)")
    ax.grid(True, ls="--", alpha=0.28)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7.0, loc="upper right")

    for stem in ["figS3_drylab_validation", "fig4_drylab_validation"]:
        fig.savefig(FIG_DIR / f"{stem}.pdf", dpi=300, bbox_inches="tight", facecolor="white")
        fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved updated de-contaminated figS3_drylab_validation.pdf & .png")


if __name__ == "__main__":
    build_figS3()
