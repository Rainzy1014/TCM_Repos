"""
Generate v1.2 Main Figure 1 (fig1_framework.pdf/.png):
Clean, wide-format, publication-grade 4-panel workflow matching Section II.B:
  - Panel a: Five-layer molecular graph (1,294 P, 494 H, 1,756 I, 16.2k T / 184k PPI,
             1,749 disease nodes [1,168 DOID + 581 non-DOID]; strictly zero P-D edges)
  - Panel b: Controlled text representations from masked-name LLM & frozen text-embedding-v4
             (Primary Whole-Formula B2 / B2-untrunc vs. 0%-drop Per-Herb controls A1/A2
             & Mechanism/Role-Permuted controls B1 / B2-RolePerm)
  - Panel c: Primary 1L-Linear HGT+LLM Backbone (2-layer 4-head HGT, herb-IDF edge prior,
             1-layer text adapter, final-layer dot/sqrt(64)+b_d, 0.6 BPR + 0.4 BCE),
             with Optional Secondary Extension (CommTCM-LLM: multi-scale anchors, role bias, InfoNCE)
  - Panel d: Multi-split & retrospective evidence audit pipeline (5-Fold CV [All / 1,168-DOID /
             Source-Disjoint], 100%-audited CS-466, Uncapped Temporal 833, & 30x10 bilingual audit)
Designed for 0.98\\textwidth in IEEE JBHI (8.5-10 pt effective print size, zero docking clutter).
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, RegularPolygon, Rectangle

FIG_DIR = Path("/Users/rainzy/tcm-comm-hgt/paper/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_NAVY   = "#1E3A5F"
C_BLUE   = "#2563EB"
C_TEAL   = "#0F766E"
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
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder
    )
    ax.add_patch(p)
    return p


def arr(ax, x1, y1, x2, y2, color="#334155", lw=1.4, rad=0.0, ls="-", zorder=6):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5.2,head_width=3.0",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=zorder
    )
    ax.add_patch(a)


def header(ax, x, y, w, letter, title, accent):
    ax.add_patch(Circle((x + 0.24, y), 0.17, facecolor=accent, edgecolor="none", zorder=5))
    ax.text(x + 0.24, y - 0.01, letter, color="white", fontsize=10.5, fontweight="bold", ha="center", va="center", zorder=6)
    ax.text(x + 0.50, y, title, color="#0F172A", fontsize=10.2, fontweight="bold", ha="left", va="center", zorder=6)
    ax.plot([x + 0.08, x + w - 0.08], [y - 0.26, y - 0.26], color=accent, lw=1.2, alpha=0.35, zorder=4)


def build_fig1():
    fig, ax = plt.subplots(figsize=(15.4, 5.10), dpi=300)
    ax.set_xlim(0, 15.4)
    ax.set_ylim(0.0, 5.10)
    ax.axis("off")

    # 4 spacious panels
    # a: 0.10..3.32 (w=3.22)
    # b: 3.54..7.22 (w=3.68)
    # c: 7.44..11.98 (w=4.54)
    # d: 12.20..15.30 (w=3.10)
    rbox(ax, 0.10, 0.10, 3.22, 4.90, fc="#F8FAFC", ec="#94A3B8", lw=1.15, r=0.16, zorder=1)
    header(ax, 0.10, 4.74, 3.22, "a", "Five-Layer Bio-Graph", C_NAVY)

    rbox(ax, 3.54, 0.10, 3.68, 4.90, fc="#FAF7FF", ec="#C4B5FD", lw=1.15, r=0.16, zorder=1)
    header(ax, 3.54, 4.74, 3.68, "b", "Controlled Text Inputs", C_PURPLE)

    rbox(ax, 7.44, 0.10, 4.54, 4.90, fc="#FFFDF7", ec="#F59E0B", lw=1.25, r=0.16, zorder=1)
    header(ax, 7.44, 4.74, 4.54, "c", "Primary 1L-Linear HGT + Ext.", C_AMBER)

    rbox(ax, 12.20, 0.10, 3.10, 4.90, fc="#F4FBF7", ec="#86EFAC", lw=1.15, r=0.16, zorder=1)
    header(ax, 12.20, 4.74, 3.10, "d", "Evaluation & Audits", C_GREEN)

    # ── PANEL a: Five-Layer Heterogeneous Graph ──
    bands = [
        (3.84, 0.52, "Formulas\n1,294 P", "#EFF6FF", C_NAVY),
        (3.12, 0.58, "Herbs\n494 H", "#FEFCE8", C_AMBER),
        (2.42, 0.56, "Ingred.\n1,756 I", "#F0FDFA", C_TEAL),
        (1.62, 0.66, "Targets\n16.2k T\n184k PPI", "#F1F5F9", C_SLATE),
        (0.92, 0.56, "Diseases\n1,749 D*", "#FFF1F2", C_ROSE),
    ]
    for by, bh, blbl, bfc, bc in bands:
        rbox(ax, 0.22, by, 2.98, bh, fc=bfc, ec="none", r=0.09, zorder=2)
        ax.text(0.30, by + bh / 2, blbl, fontsize=7.8, fontweight="bold", color=bc, ha="left", va="center", zorder=4, linespacing=1.12)

    p_pos = (2.18, 4.10)
    h_nodes = [(1.54, 3.41, C_AMBER), (1.96, 3.41, C_BLUE), (2.38, 3.41, "#60A5FA"), (2.82, 3.41, C_CORAL)]
    i_nodes = [(1.48, 2.70), (1.90, 2.70), (2.34, 2.70), (2.78, 2.70)]
    t_nodes = [(1.52, 2.08), (1.95, 2.10), (2.38, 2.08), (2.80, 2.08), (1.72, 1.78), (2.18, 1.80), (2.62, 1.78)]
    d_pos = (2.18, 1.20)

    for idx, (hx, hy, hc) in enumerate(h_nodes):
        ax.plot([p_pos[0], hx], [p_pos[1], hy], color=hc, lw=1.8 if idx == 0 else 1.1, ls="--" if idx == 3 else "-", zorder=3)
    for hi, ii in [(0,0),(0,1),(1,1),(1,2),(2,2),(2,3),(3,3)]:
        ax.plot([h_nodes[hi][0], i_nodes[ii][0]], [h_nodes[hi][1], i_nodes[ii][1]], color="#94A3B8", lw=0.9, zorder=3)
    for ii, ti in [(0,0),(0,1),(1,1),(1,2),(2,2),(2,3),(3,3)]:
        ax.plot([i_nodes[ii][0], t_nodes[ti][0]], [i_nodes[ii][1], t_nodes[ti][1]], color="#94A3B8", lw=0.85, zorder=3)
    for a_i, b_i in [(0,1),(1,2),(2,3),(0,4),(1,4),(1,5),(2,5),(2,6),(3,6),(4,5),(5,6)]:
        ax.plot([t_nodes[a_i][0], t_nodes[b_i][0]], [t_nodes[a_i][1], t_nodes[b_i][1]], color="#64748B", lw=0.9, alpha=0.75, zorder=3)
    for ti in (4, 5, 6):
        ax.plot([d_pos[0], t_nodes[ti][0]], [d_pos[1], t_nodes[ti][1]], color=C_ROSE, lw=1.05, alpha=0.8, zorder=3)

    ax.add_patch(RegularPolygon(p_pos, 6, radius=0.18, facecolor=C_NAVY, edgecolor="white", lw=1.2, zorder=5))
    ax.text(p_pos[0], p_pos[1], "P", color="white", fontsize=8.5, fontweight="bold", ha="center", va="center", zorder=6)
    for hx, hy, hc in h_nodes:
        ax.add_patch(Circle((hx, hy), 0.12, facecolor=hc, edgecolor="white", lw=1.0, zorder=5))
    for ix, iy in i_nodes:
        ax.add_patch(RegularPolygon((ix, iy), 4, radius=0.10, facecolor=C_TEAL, edgecolor="white", lw=0.8, zorder=5))
    for tx, ty in t_nodes:
        ax.add_patch(Circle((tx, ty), 0.085, facecolor=C_SLATE, edgecolor="white", lw=0.7, zorder=5))
    ax.add_patch(RegularPolygon(d_pos, 3, radius=0.18, facecolor=C_ROSE, edgecolor="white", lw=1.1, zorder=5))
    ax.text(d_pos[0], d_pos[1] - 0.03, "D", color="white", fontsize=8.0, fontweight="bold", ha="center", va="center", zorder=6)

    ax.text(2.84, 1.24, "Zero P-D\nEdges", fontsize=7.2, fontweight="bold", color=C_CORAL, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.16", fc="#FEF2F2", ec="#FCA5A5", lw=0.8), zorder=6)

    rbox(ax, 0.22, 0.22, 2.98, 0.58, fc="white", ec="#94A3B8", lw=0.85, r=0.08, zorder=3)
    ax.text(1.71, 0.59, "*1,168 DOID + 581 non-DOID nodes", fontsize=7.5, fontweight="bold", color="#1E293B", ha="center", va="center", zorder=5)
    ax.text(1.71, 0.36, "1,744 lit./trial pairs (297 P, 219 DOID)", fontsize=7.4, color="#475569", ha="center", va="center", zorder=5)

    # ── PANEL b: Controlled Text Inputs (Whole-Formula vs. Per-Herb vs. Permuted) ──
    rbox(ax, 3.70, 3.62, 3.36, 0.74, fc="white", ec="#A78BFA", lw=1.0, r=0.10, zorder=3)
    ax.text(5.38, 4.16, "Masked-Name Input (No Name/Disease)", fontsize=7.8, fontweight="bold", color=C_PURPLE, ha="center", va="center", zorder=5)
    ax.text(5.38, 3.84, "Raw herb set H_p + SymMap bio-attributes", fontsize=7.4, color="#334155", ha="center", va="center", zorder=5)

    # Whole-Formula branch (Highlighted Primary)
    rbox(ax, 3.70, 2.30, 3.36, 1.06, fc="#FEF2F2", ec="#DC2626", lw=1.35, r=0.10, zorder=3)
    ax.text(5.38, 3.16, "Whole-Formula Text (B2 / B2-untrunc)", fontsize=7.9, fontweight="bold", color="#991B1B", ha="center", va="center", zorder=5)
    ax.text(5.38, 2.84, "Role-tagged herbs + pairs + macro mech.", fontsize=7.3, color="#1E293B", ha="center", va="center", zorder=5)
    ax.text(5.38, 2.52, "B2 (192c) | B2-untrunc (0% drop, 202c)", fontsize=7.2, fontweight="bold", color="#7F1D1D", ha="center", va="center", zorder=5)

    # Per-Herb 0%-Drop Controls
    rbox(ax, 3.70, 1.12, 3.36, 1.02, fc="#EFF6FF", ec="#2563EB", lw=1.15, r=0.10, zorder=3)
    ax.text(5.38, 1.94, "0%-Missing-Herb Per-Herb Controls", fontsize=7.9, fontweight="bold", color="#1E40AF", ha="center", va="center", zorder=5)
    ax.text(5.38, 1.63, "A1-cov (153c) | A1-untrunc (220c) | A1-rand", fontsize=7.2, color="#1E293B", ha="center", va="center", zorder=5)
    ax.text(5.38, 1.32, "Neural Sets: A2-AttnPool | A2-SetTransformer", fontsize=7.2, color="#1E293B", ha="center", va="center", zorder=5)

    # Mechanism & Frozen Embedder Strip
    rbox(ax, 3.70, 0.22, 3.36, 0.74, fc="#F5F3FF", ec="#7C3AED", lw=1.0, r=0.10, zorder=3)
    ax.text(5.38, 0.74, "Mechanism: B1 (Mech) | B2-RolePerm", fontsize=7.4, fontweight="bold", color="#5B21B6", ha="center", va="center", zorder=5)
    ax.text(5.38, 0.42, "Frozen text-embedding-v4 -> 1024-d e_p, e_d", fontsize=7.1, fontweight="bold", color="#1E293B", ha="center", va="center", zorder=5)

    arr(ax, 5.38, 3.60, 5.38, 3.38, color=C_PURPLE, lw=1.3)
    arr(ax, 3.34, 3.98, 3.68, 3.98, color=C_NAVY, lw=1.5)

    # ── PANEL c: Primary 1L-Linear HGT + Secondary CommTCM-LLM Extension ──
    # Primary box (Top 65% of Panel c!)
    rbox(ax, 7.60, 1.66, 4.22, 2.74, fc="white", ec="#D97706", lw=1.5, r=0.12, zorder=3)
    ax.text(9.71, 4.18, "Primary Model: 1L-Linear HGT + LLM", fontsize=8.8, fontweight="bold", color="#92400E", ha="center", va="center", zorder=5)

    # Sub-block 1: Input fusion
    rbox(ax, 7.74, 3.28, 3.94, 0.70, fc="#FFFBEB", ec="#F59E0B", lw=0.95, r=0.08, zorder=4)
    ax.text(9.71, 3.76, "Node Init (p_drop = 0; 1-Layer Text Adapter)", fontsize=7.8, fontweight="bold", color="#78350F", ha="center", va="center", zorder=5)
    ax.text(9.71, 3.46, r"$x_p^{(0)} = u_p + 0.35\,\tilde{b}_p + 0.35\,\mathrm{GELU}(\mathrm{LN}(W_p\,\mathrm{Drop}(e_p)))$",
            fontsize=7.6, color="#1E293B", ha="center", va="center", zorder=5)

    # Sub-block 2: 2-layer 4-head HGT
    rbox(ax, 7.74, 2.48, 3.94, 0.64, fc="#EFF6FF", ec="#3B82F6", lw=0.95, r=0.08, zorder=4)
    ax.text(9.71, 2.94, "2-Layer, 4-Head HGT (dim = 64; Herb-IDF Prior)", fontsize=7.8, fontweight="bold", color="#1E3A8A", ha="center", va="center", zorder=5)
    ax.text(9.71, 2.66, "Explicit LLM role bias OFF; Herb->Formula 0.5*idf_h", fontsize=7.4, color="#334155", ha="center", va="center", zorder=5)

    # Sub-block 3: Final-layer scorer & loss
    rbox(ax, 7.74, 1.78, 3.94, 0.56, fc="#ECFDF5", ec="#10B981", lw=0.95, r=0.08, zorder=4)
    ax.text(9.71, 2.16, r"Score: $s(p,d) = (x_p^{(2)\top} x_d^{(2)})/\sqrt{64} + b_d$", fontsize=7.8, fontweight="bold", color="#065F46", ha="center", va="center", zorder=5)
    ax.text(9.71, 1.91, "Loss: 0.6 BPR + 0.4 BCE (8 neg/pos; 15-ep val sel.)", fontsize=7.4, color="#334155", ha="center", va="center", zorder=5)

    arr(ax, 9.71, 3.26, 9.71, 3.14, color="#334155", lw=1.2)
    arr(ax, 9.71, 2.46, 9.71, 2.36, color="#334155", lw=1.2)

    # Secondary Extension Box (Clearly separated dashed box below)
    rbox(ax, 7.60, 0.22, 4.22, 1.24, fc="#F8FAFC", ec="#64748B", lw=1.1, ls="--", r=0.12, zorder=3)
    ax.text(9.71, 1.24, "Secondary Extension: Multi-Scale CommTCM-LLM", fontsize=8.1, fontweight="bold", color="#334155", ha="center", va="center", zorder=5)
    ax.text(9.71, 0.90, "+ 3-scale community anchors (H/I/T) + JK-Net concat", fontsize=7.5, color="#475569", ha="center", va="center", zorder=5)
    ax.text(9.71, 0.64, "+ Explicit LLM edge role bias + ID-Drop (0.35) + InfoNCE", fontsize=7.5, color="#475569", ha="center", va="center", zorder=5)
    ax.text(9.71, 0.38, "Role: PU AUROC sensitivity (Homology / Temporal)", fontsize=7.4, fontweight="bold", color="#475569", ha="center", va="center", zorder=5)

    # Arrows from b to c
    arr(ax, 7.08, 2.82, 7.58, 3.60, color="#DC2626", lw=1.6)
    arr(ax, 7.08, 1.62, 7.58, 3.45, color="#2563EB", lw=1.3, ls="--")

    # ── PANEL d: Multi-Split & Retrospective Evidence Audit ──
    cards_d = [
        (3.40, 1.00, "#ECFDF5", "#059669", "1. 5-Fold Cold-Start CV (297 P)",
         "All 1,749 | Pure 1,168-DOID retrain\nEvidence-Source-Disjoint retrain"),
        (2.30, 0.98, "#EFF6FF", "#2563EB", "2. Audited Cold-Start & Twins",
         "100% CS-466 verbatim (164 orig.)\n896 twins (T514/T316; 3 cluster units)"),
        (1.22, 0.96, "#FFFBEB", "#D97706", "3. Uncapped Temporal (833 p.)",
         "Full pagination on 26 capped P\nBeats per-herb & Herb-IDF kNN"),
        (0.22, 0.88, "#FDF2F8", "#BE123C", "4. 30x10 Retrospective Audit",
         "Gen-1 bilingual (686) & Gen-2 EN (2,175)\nExploratory pre-2023 omission recall"),
    ]
    for cy, ch, cfc, cec, ctitle, cbody in cards_d:
        rbox(ax, 12.34, cy, 2.82, ch, fc=cfc, ec=cec, lw=1.05, r=0.10, zorder=3)
        ax.text(13.75, cy + ch - 0.22, ctitle, fontsize=8.0, fontweight="bold", color=cec, ha="center", va="center", zorder=5)
        ax.text(13.75, cy + (ch - 0.34) / 2, cbody, fontsize=7.35, color="#1E293B", ha="center", va="center", zorder=5, linespacing=1.28)

    arr(ax, 11.84, 2.75, 12.32, 3.85, color=C_GREEN, lw=1.4)
    arr(ax, 11.84, 2.50, 12.32, 2.78, color=C_GREEN, lw=1.3)
    arr(ax, 11.84, 2.25, 12.32, 1.70, color=C_GREEN, lw=1.3)
    arr(ax, 11.84, 2.00, 12.32, 0.66, color=C_GREEN, lw=1.3)

    fig.savefig(FIG_DIR / "fig1_framework.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(FIG_DIR / "fig1_framework.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Saved crisp v1.2 fig1_framework.pdf & .png")


if __name__ == "__main__":
    build_fig1()
