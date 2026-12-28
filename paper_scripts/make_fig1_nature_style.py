"""
Redesign Figure 1 (fig1_framework.pdf/.png) to Nature Medicine / IEEE JBHI
visual publication standards:
  - Visual-first, iconic, low-text, high-signal 4-panel architecture
  - Panel a: Drawn 5-layer heterogeneous bio-graph topology (Formula -> Herbs w/ Gold Monarch & Red Hub Licorice -> Ingredients -> STRING PPI Cluster <- Disease Module, with explicit No-P-D-Leakage cross)
  - Panel b: Masked-Name LLM Prior Module (Anonymized Formula card w/ red MASKED strike-throughs -> LLM engine -> Mini Jun-Chen-Zuo-Shi bar chart + 1024-d heatmap strips)
  - Panel c: CommTCM-LLM Dual-Scale Encoder (Top: Role-Guided HGT star-graph w/ suppressed Licorice edge 0.022 & Soft-KL dual density curve; Bottom: 3-Scale Community Anchor w/ attention bars [0.58, 0.21, 0.20] & InfoNCE contrast; Right: Decoupled 3-track scorer -> Ranked Diseases)
  - Panel d: 4-Layer Dry-Lab Validation (Actual miniature null-distribution Z-score plot, Reactome enrichment lollipops, ligand-in-pocket binding icon, & grounded audit card)
"""

import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import (
    FancyBboxPatch,
    FancyArrowPatch,
    Circle,
    RegularPolygon,
    Polygon,
    Rectangle,
    Arc,
)

FIG_DIR = "./paper/figures"
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

# Editorial Nature / IEEE Palette
C_NAVY = "#1E3A5F"       # Formula / Primary dark
C_BLUE = "#2E6F9E"       # Herb / Graph blue
C_TEAL = "#0F766E"       # Ingredient / Bio
C_SLATE = "#475569"      # Target / Neutral
C_AMBER = "#D97706"      # Monarch Herb / Attention highlight
C_CORAL = "#DC2626"      # Hub-herb noise / Alert
C_ROSE = "#BE123C"       # Disease module
C_PURPLE = "#6D28D9"     # LLM semantic stream
C_GREEN = "#15803D"      # Dry-lab verification
C_BG_A = "#F8FAFC"
C_BG_B = "#FAF7FF"
C_BG_C = "#FFFDF7"
C_BG_D = "#F4FBF7"
C_BORDER = "#CBD5E1"


def rbox(ax, x, y, w, h, fc="white", ec=C_BORDER, lw=1.0, r=0.14, ls="-", zorder=2, shadow=False):
    if shadow:
        sh = FancyBboxPatch(
            (x + 0.04, y - 0.04), w, h,
            boxstyle=f"round,pad=0.02,rounding_size={r}",
            facecolor="#94A3B8", edgecolor="none", alpha=0.18, zorder=zorder - 0.5
        )
        ax.add_patch(sh)
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder
    )
    ax.add_patch(p)
    return p


def arr(ax, x1, y1, x2, y2, color="#334155", lw=1.3, rad=0.0, ls="-", style="-|>,head_length=4.8,head_width=2.8", zorder=6):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style,
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=zorder
    )
    ax.add_patch(a)


def panel_header(ax, x, y, w, letter, title, accent):
    # Nature-style bold lowercase badge + crisp title
    badge = Circle((x + 0.22, y), 0.16, facecolor=accent, edgecolor="none", zorder=5)
    ax.add_patch(badge)
    ax.text(x + 0.22, y - 0.01, letter, color="white", fontsize=9.5, fontweight="bold", ha="center", va="center", zorder=6)
    ax.text(x + 0.46, y, title, color="#0F172A", fontsize=9.0, fontweight="bold", ha="left", va="center", zorder=6)
    ax.plot([x + 0.08, x + w - 0.08], [y - 0.24, y - 0.24], color=accent, lw=1.1, alpha=0.35, zorder=4)


def draw_vector_strip(ax, x, y, w, h, vals, cmap_name="viridis", ec="#475569", zorder=5):
    n = len(vals)
    cw = w / n
    cmap = plt.get_cmap(cmap_name)
    for i, v in enumerate(vals):
        ax.add_patch(Rectangle((x + i * cw, y), cw, h, facecolor=cmap(v), edgecolor="none", zorder=zorder))
    ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor=ec, lw=0.7, zorder=zorder + 1))


def build_fig1():
    fig, ax = plt.subplots(figsize=(15.2, 5.65), dpi=300)
    ax.set_xlim(0, 15.2)
    ax.set_ylim(-0.10, 5.50)
    ax.axis("off")

    # ==================================================================
    # 4 OUTER STAGE CARDS
    # ==================================================================
    # Panel a: (0.12 .. 3.45)  w=3.33
    # Panel b: (3.68 .. 6.62)  w=2.94
    # Panel c: (6.85 .. 11.98) w=5.13
    # Panel d: (12.21 .. 15.08) w=2.87
    rbox(ax, 0.12, 0.14, 3.33, 5.22, fc=C_BG_A, ec="#94A3B8", lw=1.1, r=0.18, zorder=1)
    panel_header(ax, 0.12, 5.10, 3.33, "a", "Leakage-Controlled Bio-Graph", C_NAVY)

    rbox(ax, 3.68, 0.14, 2.94, 5.22, fc=C_BG_B, ec="#C4B5FD", lw=1.1, r=0.18, zorder=1)
    panel_header(ax, 3.68, 5.10, 2.94, "b", "Masked-Name LLM Priors", C_PURPLE)

    rbox(ax, 6.85, 0.14, 5.13, 5.22, fc=C_BG_C, ec="#FCD34D", lw=1.1, r=0.18, zorder=1)
    panel_header(ax, 6.85, 5.10, 5.13, "c", "CommTCM-LLM Dual-Scale Architecture", C_AMBER)

    rbox(ax, 12.21, 0.14, 2.87, 5.22, fc=C_BG_D, ec="#86EFAC", lw=1.1, r=0.18, zorder=1)
    panel_header(ax, 12.21, 5.10, 2.87, "d", "Dry-Lab & Evidence Audit", C_GREEN)

    # ==================================================================
    # PANEL a: MULTI-SCALE HETEROGENEOUS NETWORK TOPOLOGY
    # ==================================================================
    # Subtle horizontal scale bands
    bands = [
        (4.12, 0.56, "Formulas\n1,294 P", "#EFF6FF", C_NAVY),
        (3.26, 0.72, "Herbs\n494 H", "#FEFCE8", C_AMBER),
        (2.42, 0.68, "Ingred.\n1,756 I", "#F0FDFA", C_TEAL),
        (1.36, 0.90, "Targets\n16.2k T\n184k PPI", "#F1F5F9", C_SLATE),
        (0.68, 0.54, "Diseases\n1,749 D", "#FFF1F2", C_ROSE),
    ]
    for by, bh, blbl, bfc, bc in bands:
        rbox(ax, 0.24, by, 3.09, bh, fc=bfc, ec="none", r=0.10, zorder=2)
        ax.text(0.32, by + bh / 2, blbl, fontsize=6.6, fontweight="bold", color=bc, ha="left", va="center", zorder=4, linespacing=1.15)

    # Nodes inside Panel a (x in 1.25 .. 3.20)
    p_pos = (2.15, 4.40)
    h_nodes = [
        (1.42, 3.62, C_AMBER, "Jun", 0.15),   # Monarch
        (1.92, 3.62, C_BLUE, "Chen", 0.12),
        (2.42, 3.62, "#60A5FA", "Zuo", 0.11),
        (2.96, 3.62, C_CORAL, "Hub", 0.16),   # Glycyrrhiza hub!
    ]
    i_nodes = [(1.35, 2.76), (1.78, 2.76), (2.22, 2.76), (2.65, 2.76), (3.02, 2.76)]
    t_nodes = [
        (1.38, 1.98), (1.75, 2.04), (2.15, 1.95), (2.55, 2.02), (2.95, 1.94),
        (1.55, 1.58), (1.98, 1.62), (2.42, 1.56), (2.82, 1.60),
    ]
    d_pos = (2.15, 0.95)

    # Edges P-H
    for hx, hy, hc, htag, hr in h_nodes:
        lw_e = 2.0 if htag == "Jun" else (1.4 if htag == "Hub" else 1.0)
        ls_e = "--" if htag == "Hub" else "-"
        ax.plot([p_pos[0], hx], [p_pos[1], hy], color=hc, lw=lw_e, ls=ls_e, alpha=0.8, zorder=3)

    # Edges H-I
    hi_pairs = [(0, 0), (0, 1), (1, 1), (1, 2), (2, 2), (2, 3), (3, 3), (3, 4), (3, 2)]
    for hi, ii in hi_pairs:
        ax.plot([h_nodes[hi][0], i_nodes[ii][0]], [h_nodes[hi][1], i_nodes[ii][1]], color="#94A3B8", lw=0.8, zorder=3)

    # Edges I-T
    it_pairs = [(0, 0), (0, 1), (1, 1), (1, 2), (2, 2), (2, 3), (3, 3), (3, 4), (4, 4)]
    for ii, ti in it_pairs:
        ax.plot([i_nodes[ii][0], t_nodes[ti][0]], [i_nodes[ii][1], t_nodes[ti][1]], color="#94A3B8", lw=0.75, zorder=3)

    # STRING PPI edges among Targets (T-T)
    ppi_pairs = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (1, 5), (1, 6), (2, 6), (2, 7), (3, 7), (4, 8), (5, 6), (6, 7), (7, 8)]
    for a_i, b_i in ppi_pairs:
        ax.plot([t_nodes[a_i][0], t_nodes[b_i][0]], [t_nodes[a_i][1], t_nodes[b_i][1]], color="#64748B", lw=0.85, alpha=0.7, zorder=3)

    # Edges D-T
    for ti in (5, 6, 7, 8):
        ax.plot([d_pos[0], t_nodes[ti][0]], [d_pos[1], t_nodes[ti][1]], color=C_ROSE, lw=0.95, alpha=0.75, zorder=3)

    # Draw Nodes
    # Formula hexagon
    ax.add_patch(RegularPolygon(p_pos, numVertices=6, radius=0.19, facecolor=C_NAVY, edgecolor="white", lw=1.2, zorder=5))
    ax.text(p_pos[0], p_pos[1], "P", color="white", fontsize=8.0, fontweight="bold", ha="center", va="center", zorder=6)
    ax.text(2.85, 4.44, "SymMap\nBio-Attrs", fontsize=6.0, color=C_NAVY, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#93C5FD", lw=0.7), zorder=5)

    # Herbs
    for hx, hy, hc, htag, hr in h_nodes:
        ax.add_patch(Circle((hx, hy), hr, facecolor=hc, edgecolor="white", lw=1.0, zorder=5))
        ax.text(hx, hy, htag[0], color="white", fontsize=6.2, fontweight="bold", ha="center", va="center", zorder=6)
    ax.text(2.96, 3.32, "Licorice\n47.8%", fontsize=5.5, color=C_CORAL, fontweight="bold", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.06", fc="#FEFCE8", ec="none", alpha=0.9), zorder=6)
    ax.text(1.42, 3.35, "Monarch", fontsize=5.6, color=C_AMBER, fontweight="bold", ha="center", va="center", zorder=6)

    # Ingredients (diamonds)
    for ix, iy in i_nodes:
        ax.add_patch(RegularPolygon((ix, iy), numVertices=4, radius=0.10, facecolor=C_TEAL, edgecolor="white", lw=0.8, zorder=5))

    # Targets (circles)
    for tx, ty in t_nodes:
        ax.add_patch(Circle((tx, ty), 0.085, facecolor=C_SLATE, edgecolor="white", lw=0.7, zorder=5))

    # Disease (triangle / pill)
    ax.add_patch(RegularPolygon(d_pos, numVertices=3, radius=0.19, facecolor=C_ROSE, edgecolor="white", lw=1.1, zorder=5))
    ax.text(d_pos[0], d_pos[1] - 0.03, "D", color="white", fontsize=7.5, fontweight="bold", ha="center", va="center", zorder=6)

    # Explicit "No P-D Leakage" curved dashed arrow on far right of Panel a
    arr(ax, 2.36, 4.38, 2.36, 0.96, color=C_CORAL, lw=1.0, rad=-0.42, ls=":", style="<->,head_length=4,head_width=2.5", zorder=4)
    ax.text(3.04, 1.05, "No P-D\nin Graph", fontsize=5.7, fontweight="bold", color=C_CORAL, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.14", fc="#FEF2F2", ec="#FCA5A5", lw=0.7), zorder=6)

    # Bottom clinical splits strip
    rbox(ax, 0.24, 0.24, 3.09, 0.36, fc="white", ec="#94A3B8", lw=0.8, r=0.08, zorder=3)
    ax.text(1.78, 0.42, "1,744 Lit./Trial Pairs: Warm|Cold|Homol.|>=2023", fontsize=5.8, fontweight="bold", color="#1E293B", ha="center", va="center", zorder=5)

    # ==================================================================
    # PANEL b: MASKED-NAME LLM PHARMACOLOGICAL PRIORS
    # ==================================================================
    # 1) Anonymized Formula Card
    rbox(ax, 3.84, 3.60, 2.62, 1.12, fc="white", ec="#A78BFA", lw=1.0, r=0.12, shadow=True, zorder=3)
    ax.text(5.15, 4.56, "Anonymized Prompt Input", fontsize=7.3, fontweight="bold", color=C_PURPLE, ha="center", va="center", zorder=5)
    # Struck-out tags for Formula Name & Disease
    rbox(ax, 3.96, 4.18, 1.12, 0.25, fc="#FEE2E2", ec="#F87171", lw=0.7, r=0.06, zorder=4)
    ax.text(4.52, 4.305, "Formula Name", fontsize=6.0, color="#991B1B", ha="center", va="center", zorder=5)
    ax.plot([4.02, 5.02], [4.305, 4.305], color=C_CORAL, lw=1.3, zorder=6)

    rbox(ax, 5.20, 4.18, 1.14, 0.25, fc="#FEE2E2", ec="#F87171", lw=0.7, r=0.06, zorder=4)
    ax.text(5.77, 4.305, "Disease Labels", fontsize=6.0, color="#991B1B", ha="center", va="center", zorder=5)
    ax.plot([5.26, 6.28], [4.305, 4.305], color=C_CORAL, lw=1.3, zorder=6)

    ax.text(5.15, 3.92, "ID: Formula_042  (Name Masked)", fontsize=6.2, family="monospace", color="#334155", ha="center", va="center", zorder=5)
    ax.text(5.15, 3.72, "Herbs: [Coptis, Zingiber, Scutellaria, ...]", fontsize=5.9, color="#475569", ha="center", va="center", zorder=5)

    # 2) LLM Engine pill
    rbox(ax, 4.02, 2.74, 2.26, 0.56, fc=C_PURPLE, ec="#4C1D95", lw=1.0, r=0.12, shadow=True, zorder=4)
    ax.text(5.15, 3.10, "LLM Backbone + Text Emb.", fontsize=7.3, fontweight="bold", color="white", ha="center", va="center", zorder=5)
    ax.text(5.15, 2.88, "Qwen4-Max / Qwen3.8f / DeepSeek-V3", fontsize=5.6, color="#EDE9FE", ha="center", va="center", zorder=5)
    arr(ax, 5.15, 3.58, 5.15, 3.33, color=C_PURPLE, lw=1.5)

    # 3) Output 1: Mini Jun-Chen-Zuo-Shi Role Prior Bar Chart
    rbox(ax, 3.88, 1.42, 2.58, 1.04, fc="white", ec="#D97706", lw=0.95, r=0.12, shadow=True, zorder=3)
    ax.text(5.17, 2.32, r"Compatibility Role Prior $p_{\mathrm{LLM}}(h|p)$", fontsize=6.8, fontweight="bold", color="#92400E", ha="center", va="center", zorder=5)
    role_bars = [
        ("Jun (Monarch)", 1.00, C_AMBER, 2.10),
        ("Chen (Minister)", 0.72, "#F59E0B", 1.91),
        ("Zuo (Assistant)", 0.45, "#60A5FA", 1.72),
        ("Shi (Envoy)", 0.18, C_CORAL, 1.53),
    ]
    for rlbl, rval, rcol, ry in role_bars:
        ax.text(4.84, ry, rlbl, fontsize=5.7, color="#334155", ha="right", va="center", zorder=5)
        ax.add_patch(Rectangle((4.90, ry - 0.05), rval * 1.24, 0.10, facecolor=rcol, edgecolor="none", zorder=5))
    ax.text(6.28, 1.56, "96.7%\ncov.", fontsize=5.4, color="#64748B", ha="center", va="center", zorder=5)

    # 4) Output 2: Macro Semantic Embedding Heatmaps
    rbox(ax, 3.88, 0.34, 2.58, 0.90, fc="white", ec="#8B5CF6", lw=0.95, r=0.12, shadow=True, zorder=3)
    ax.text(5.17, 1.10, r"Macro Semantics ($\mathbf{z}_p^{\mathrm{mac}}, \mathbf{z}_d^{\mathrm{mac}}$)", fontsize=6.8, fontweight="bold", color=C_PURPLE, ha="center", va="center", zorder=5)
    rng = np.random.default_rng(7)
    ax.text(4.20, 0.81, r"$\mathbf{z}_p^{\mathrm{mac}}$", fontsize=6.8, color=C_NAVY, ha="center", va="center", zorder=5)
    draw_vector_strip(ax, 4.46, 0.72, 1.84, 0.17, rng.uniform(0.15, 0.92, 16), cmap_name="PuBu", ec=C_NAVY)
    ax.text(4.20, 0.53, r"$\mathbf{z}_d^{\mathrm{mac}}$", fontsize=6.8, color=C_ROSE, ha="center", va="center", zorder=5)
    draw_vector_strip(ax, 4.46, 0.44, 1.84, 0.17, rng.uniform(0.15, 0.92, 16), cmap_name="RdPu", ec=C_ROSE)

    # Clean non-crossing internal arrows inside Panel b:
    # LLM -> Role Prior (center-down)
    arr(ax, 5.15, 2.74, 5.15, 2.49, color=C_AMBER, lw=1.4)
    # LLM -> Macro Semantics routed cleanly along left gutter (x=3.77)
    ax.plot([4.02, 3.77, 3.77], [2.98, 2.98, 0.80], color=C_PURPLE, lw=1.2, zorder=4)
    arr(ax, 3.77, 0.80, 3.88, 0.80, color=C_PURPLE, lw=1.2)

    # ==================================================================
    # PANEL c: CommTCM-LLM DUAL-SCALE ENCODER & DECOUPLED SCORING
    # ==================================================================
    # Upper Left: Two-Regime HGT (Star graph w/ Monarch boost & Licorice suppression + KL curve)
    rbox(ax, 7.02, 2.86, 2.80, 1.86, fc="white", ec="#E65100", lw=1.0, r=0.12, shadow=True, zorder=3)
    ax.text(8.42, 4.56, "Two-Regime HGT (1L-Lin / CommTCM)", fontsize=6.8, fontweight="bold", color="#B45309", ha="center", va="center", zorder=5)

    # Mini HGT attention star graph on left half of box
    cx_h, cy_h = 7.98, 3.62
    ax.add_patch(RegularPolygon((cx_h, cy_h), numVertices=6, radius=0.18, facecolor=C_NAVY, edgecolor="white", lw=1.0, zorder=6))
    ax.text(cx_h, cy_h, r"$\mathbf{h}_p$", color="white", fontsize=6.8, fontweight="bold", ha="center", va="center", zorder=7)

    src_herbs = [
        (7.28, 4.10, C_AMBER, "Jun", 2.6, "-", "0.69"),
        (7.24, 3.58, C_BLUE, "Chen", 1.5, "-", "0.21"),
        (7.32, 3.08, C_CORAL, "Hub", 0.75, "--", "0.02"),
    ]
    for sx, sy, sc, st, slw, sls, swt in src_herbs:
        arr(ax, sx + 0.10, sy, cx_h - 0.14, cy_h, color=sc, lw=slw, ls=sls, zorder=5)
        ax.add_patch(Circle((sx, sy), 0.115, facecolor=sc, edgecolor="white", lw=0.8, zorder=6))
        ax.text(sx, sy, st[0], color="white", fontsize=5.8, fontweight="bold", ha="center", va="center", zorder=7)
        ax.text((sx + cx_h) / 2 - 0.03, (sy + cy_h) / 2 + 0.11, swt, fontsize=5.8, fontweight="bold", color=sc, ha="center", va="center", zorder=7)

    # Mini Soft-Prior KL dual-curve graphic on right half of box
    kx = np.linspace(0, 1, 60)
    k_p = np.exp(-((kx - 0.38) / 0.18) ** 2) * 0.55
    k_q = np.exp(-((kx - 0.52) / 0.21) ** 2) * 0.50
    gx0, gy0, gw = 8.48, 3.30, 1.18
    ax.fill_between(gx0 + kx * gw, gy0, gy0 + k_p, color=C_PURPLE, alpha=0.20, zorder=4)
    ax.plot(gx0 + kx * gw, gy0 + k_p, color=C_PURPLE, lw=1.2, zorder=5)
    ax.fill_between(gx0 + kx * gw, gy0, gy0 + k_q, color=C_AMBER, alpha=0.22, zorder=4)
    ax.plot(gx0 + kx * gw, gy0 + k_q, color=C_AMBER, lw=1.2, ls="--", zorder=5)
    ax.plot([gx0, gx0 + gw], [gy0, gy0], color="#94A3B8", lw=0.7, zorder=4)
    ax.text(gx0 + gw / 2, 4.10, "Role Alignment (Mon.)", fontsize=5.9, fontweight="bold", color="#4C1D95", ha="center", va="center", zorder=6)
    ax.text(gx0 + gw / 2, 3.12, r"$D_{\mathrm{KL}}(q_\phi \| p_{\mathrm{LLM}})$", fontsize=6.0, color="#475569", ha="center", va="center", zorder=6)

    # Bottom Left: Multi-Scale Community Anchor + InfoNCE
    rbox(ax, 7.02, 0.36, 2.78, 2.20, fc="white", ec=C_TEAL, lw=1.0, r=0.12, shadow=True, zorder=3)
    ax.text(8.41, 2.41, "Multi-Scale Community Anchor", fontsize=7.0, fontweight="bold", color=C_TEAL, ha="center", va="center", zorder=5)

    # 3 stacked miniature scale cards + learned semantic attention weights
    scales = [
        (7.14, 1.82, "Herb Scale (H)", C_BLUE, 0.58),
        (7.14, 1.32, "Ingred. Scale (I)", C_TEAL, 0.21),
        (7.14, 0.82, "PPI Target (T)", C_SLATE, 0.20),
    ]
    for sx, sy, slbl, scol, sw in scales:
        rbox(ax, sx, sy, 1.24, 0.36, fc="#F8FAFC", ec=scol, lw=0.85, r=0.07, zorder=4)
        ax.text(sx + 0.62, sy + 0.18, slbl, fontsize=6.0, fontweight="bold", color=scol, ha="center", va="center", zorder=5)
        # Attention weight arrow + value
        arr(ax, sx + 1.26, sy + 0.18, 8.86, 1.50, color=scol, lw=0.7 + 2.2 * sw, zorder=5)
        ax.text(8.60, sy + 0.24, f"{sw:.2f}", fontsize=5.7, fontweight="bold", color=scol, ha="center", va="center", zorder=6)

    # Formula Community vector c_p & Disease Module c_d
    rbox(ax, 8.88, 1.28, 0.82, 0.44, fc="#CCFBF1", ec=C_TEAL, lw=1.0, r=0.08, zorder=5)
    ax.text(9.29, 1.50, r"$\mathbf{c}_p$", fontsize=8.5, fontweight="bold", color="#115E59", ha="center", va="center", zorder=6)

    rbox(ax, 8.88, 0.46, 0.82, 0.40, fc="#FFE4E6", ec=C_ROSE, lw=1.0, r=0.08, zorder=5)
    ax.text(9.29, 0.66, r"$\mathbf{c}_d$", fontsize=8.5, fontweight="bold", color=C_ROSE, ha="center", va="center", zorder=6)
    ax.text(7.80, 0.56, r"Cross-Scale InfoNCE", fontsize=6.1, fontweight="bold", color=C_PURPLE, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.14", fc="#F5F3FF", ec="#C4B5FD", lw=0.7), zorder=6)
    ax.text(9.29, 1.07, r"$\mathcal{L}_{\mathrm{micro}}, \mathcal{L}_{\mathrm{macro}}$", fontsize=5.8, color="#334155", ha="center", va="center", zorder=6)

    # Vertical InfoNCE double arrow between HGT & Community
    arr(ax, 8.00, 2.86, 8.00, 2.58, color="#0F766E", lw=1.2, style="<->,head_length=4,head_width=2.5")

    # Right side of Panel c: Decoupled Dual-Scale Scorer + Ranked Predictions
    rbox(ax, 10.04, 1.88, 1.80, 2.84, fc="white", ec="#B91C1C", lw=1.05, r=0.12, shadow=True, zorder=3)
    ax.text(10.94, 4.54, "Decoupled Scorer", fontsize=7.2, fontweight="bold", color="#991B1B", ha="center", va="center", zorder=5)

    tracks = [
        (3.86, "Local HGT", r"$\frac{1}{\sqrt{d}}\mathbf{h}_p^\top\mathbf{h}_d$", "#FFF7ED", "#EA580C"),
        (3.14, "Community", r"$\beta\tau_c\cos(\mathbf{c}_p,\mathbf{c}_d)$", "#F0FDFA", C_TEAL),
        (2.42, "Macro LLM", r"$\gamma\tau_m\cos(\mathbf{z}_p,\mathbf{z}_d)$", "#F5F3FF", C_PURPLE),
    ]
    for ty, tname, tmath, tfc, tec in tracks:
        rbox(ax, 10.16, ty, 1.56, 0.54, fc=tfc, ec=tec, lw=0.85, r=0.08, zorder=4)
        ax.text(10.94, ty + 0.39, tname, fontsize=6.0, fontweight="bold", color=tec, ha="center", va="center", zorder=5)
        ax.text(10.94, ty + 0.16, tmath, fontsize=6.2, color="#1E293B", ha="center", va="center", zorder=5)

    ax.text(10.94, 2.12, r"$s(p,d) = \sum + b_d$", fontsize=6.6, fontweight="bold", color="#991B1B", ha="center", va="center", zorder=5)

    # Bottom right of Panel c: Ranked Prospective Indications card
    rbox(ax, 10.04, 0.30, 1.80, 1.34, fc="#FEFCE8", ec=C_AMBER, lw=0.95, r=0.12, shadow=True, zorder=3)
    ax.text(10.94, 1.48, "Temporal Retrieval", fontsize=6.8, fontweight="bold", color="#92400E", ha="center", va="center", zorder=5)
    ranks = [
        ("#1  Cirrhosis", 1.18, "#C84B31"),
        ("#2  Depression", 0.94, "#D97706"),
        ("#3  MASLD / CKD", 0.70, "#2E6F9E"),
        ("#5  Colitis", 0.46, "#0F766E"),
    ]
    for rtxt, ry, rcol in ranks:
        ax.add_patch(Circle((10.22, ry), 0.05, facecolor=rcol, edgecolor="none", zorder=5))
        ax.text(10.33, ry, rtxt, fontsize=6.1, fontweight="bold", color="#1E293B", ha="left", va="center", zorder=5)

    arr(ax, 10.94, 1.88, 10.94, 1.66, color="#991B1B", lw=1.4)

    # Cross-panel connectors routed strictly through open channels (ZERO text crossings!)
    # 1) Panel a -> Panel b (Formula composition into Anonymized Prompt)
    arr(ax, 3.45, 4.18, 3.84, 4.18, color=C_PURPLE, lw=1.4)
    # 2) Panel a -> Panel c (Bio-Graph topology routed cleanly along bottom gutter y=0.06 -> x=6.74 -> Community & HGT)
    ax.plot([3.33, 3.56, 3.56, 6.73, 6.73], [1.76, 1.76, 0.06, 0.06, 1.60], color=C_TEAL, lw=1.2, ls="--", zorder=4)
    arr(ax, 6.73, 1.60, 7.02, 1.60, color=C_TEAL, lw=1.2, ls="--")
    ax.text(5.15, 0.08, "Multi-Scale Graph Topology & Bio-Attributes", fontsize=5.6, fontweight="bold", color=C_TEAL, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none"), zorder=5)
    # 3) Panel b Role Prior -> Panel c Role-Guided HGT
    arr(ax, 6.48, 2.02, 7.00, 3.55, color=C_AMBER, lw=1.4, rad=-0.08)
    # 4) Panel b Macro Semantics -> Panel c Cross-Scale InfoNCE & Macro LLM track via open bottom-center channel (y=0.22 -> x=9.92 -> y=2.69)
    ax.plot([6.48, 6.92, 6.92, 9.92, 9.92], [0.68, 0.68, 0.22, 0.22, 2.69], color=C_PURPLE, lw=1.2, ls="--", zorder=4)
    arr(ax, 9.92, 2.69, 10.15, 2.69, color=C_PURPLE, lw=1.2, ls="--")
    # Small branch up into Community Anchor for Cross-Scale InfoNCE
    arr(ax, 7.80, 0.22, 7.80, 0.36, color=C_PURPLE, lw=1.1, ls="--")
    # 5) Panel c internal -> Decoupled Scorer
    arr(ax, 9.82, 3.90, 10.14, 4.10, color="#EA580C", lw=1.3)
    arr(ax, 9.72, 1.50, 10.14, 3.40, color=C_TEAL, lw=1.3, rad=-0.10)

    # ==================================================================
    # PANEL d: DE-CONTAMINATED DRY-LAB & VERBATIM EVIDENCE AUDIT
    # ==================================================================
    # Card 1: De-Contaminated No-PPI-Clean STRING v12 Paired N=20
    rbox(ax, 12.37, 3.68, 2.55, 1.04, fc="white", ec="#22C55E", lw=0.95, r=0.11, shadow=True, zorder=3)
    ax.text(13.64, 4.56, "1. No-PPI-Clean STRING", fontsize=6.9, fontweight="bold", color=C_GREEN, ha="center", va="center", zorder=5)
    zx = np.linspace(-3.5, 3.5, 60)
    zy = np.exp(-0.5 * zx ** 2) * 0.42
    ax.fill_between(13.85 + zx * 0.24, 3.82, 3.82 + zy, color="#94A3B8", alpha=0.45, zorder=4)
    ax.plot(13.85 + zx * 0.24, 3.82 + zy, color="#475569", lw=1.0, zorder=5)
    ax.plot([12.52, 14.76], [3.82, 3.82], color="#64748B", lw=0.7, zorder=4)
    arr(ax, 12.78, 4.28, 12.78, 3.85, color=C_CORAL, lw=1.6, zorder=6)
    ax.text(12.82, 4.37, "Z=-5.25", fontsize=6.1, fontweight="bold", color=C_CORAL, ha="center", va="center", zorder=6)
    ax.text(14.12, 4.35, "15/20, p=0.0028", fontsize=5.8, fontweight="bold", color=C_GREEN, ha="center", va="center", zorder=6)
    ax.text(13.64, 3.75, "vs -3.07 | dis-clust p=0.031/0.047", fontsize=5.8, color="#475569", ha="center", va="center", zorder=6)

    # Card 2: Matched-Statistic Reactome Control (Honest Null / Inconclusive)
    rbox(ax, 12.37, 2.48, 2.55, 1.04, fc="white", ec="#94A3B8", lw=0.95, r=0.11, shadow=True, zorder=3)
    ax.text(13.64, 3.36, "2. Reactome (Matched)", fontsize=7.2, fontweight="bold", color="#334155", ha="center", va="center", zorder=5)
    pws = [
        ("With-React.", 0.88, C_BLUE, 3.06, "1.27 vs 0.86"),
        ("No-React.",   0.82, C_TEAL, 2.74, "1.17 vs 0.85"),
    ]
    for plbl, plen, pcol, py, ptxt in pws:
        ax.text(13.18, py, plbl, fontsize=6.0, color="#334155", ha="right", va="center", zorder=5)
        ax.plot([13.23, 13.23 + plen], [py, py], color=pcol, lw=1.7, zorder=4)
        ax.add_patch(Circle((13.23 + plen, py), 0.06, facecolor=pcol, edgecolor="white", lw=0.6, zorder=5))
        ax.text(14.22, py, ptxt, fontsize=5.8, color="#475569", ha="left", va="center", zorder=5)
    ax.text(13.64, 2.56, "Paired p=0.11 / 0.063 (inconclusive)", fontsize=5.7, fontweight="bold", color="#64748B", ha="center", va="center", zorder=5)

    # Card 3: Mini 3D Docking Pocket & ADMET Icon (Scoped Prioritization)
    rbox(ax, 12.37, 1.28, 2.55, 1.04, fc="white", ec="#22C55E", lw=0.95, r=0.11, shadow=True, zorder=3)
    ax.text(13.64, 2.16, "3. Scoped Vina & ADMET", fontsize=7.2, fontweight="bold", color=C_GREEN, ha="center", va="center", zorder=5)
    arc = Arc((12.92, 1.66), 0.72, 0.56, angle=0, theta1=140, theta2=40, color=C_NAVY, lw=2.2, zorder=4)
    ax.add_patch(arc)
    ax.add_patch(RegularPolygon((12.92, 1.68), numVertices=6, radius=0.14, facecolor=C_AMBER, edgecolor="#78350F", lw=0.8, zorder=5))
    ax.plot([12.92, 13.15], [1.68, 1.50], color=C_GREEN, ls="--", lw=1.2, zorder=6)
    ax.text(14.08, 1.88, "Score -8.36", fontsize=6.8, fontweight="bold", color=C_CORAL, ha="center", va="center", zorder=5)
    ax.text(14.08, 1.64, "Berberine-PTGS2", fontsize=6.0, color="#334155", ha="center", va="center", zorder=5)
    ax.text(14.08, 1.43, "5IKR 0.78A | 2PRG 1.82A", fontsize=5.7, fontweight="bold", color=C_GREEN, ha="center", va="center", zorder=5)

    # Card 4: Study-Level Verbatim Bilingual Evidence Audit
    rbox(ax, 12.37, 0.28, 2.55, 0.84, fc="#F0F9FF", ec="#0284C7", lw=0.95, r=0.11, shadow=True, zorder=3)
    ax.text(13.64, 0.94, "4. Verbatim Evidence Audit", fontsize=7.2, fontweight="bold", color="#0369A1", ha="center", va="center", zorder=5)
    rbox(ax, 12.46, 0.36, 0.96, 0.42, fc="white", ec="#38BDF8", lw=0.8, r=0.06, zorder=4)
    ax.text(12.94, 0.57, "686 Non-PPR\n(13 NCT; 9 Excl.)", fontsize=5.6, fontweight="bold", color="#0369A1", ha="center", va="center", zorder=5)
    arr(ax, 13.44, 0.57, 13.66, 0.57, color="#0284C7", lw=1.2)
    rbox(ax, 13.68, 0.36, 1.16, 0.42, fc="white", ec="#0284C7", lw=0.8, r=0.06, zorder=4)
    ax.text(14.26, 0.57, "301/301 Literal\n" + r"$\kappa_{\mathrm{orig}} = 0.975$", fontsize=5.8, fontweight="bold", color="#0F172A", ha="center", va="center", zorder=5)

    # Connectors c -> d
    arr(ax, 11.84, 3.15, 12.35, 4.18, color=C_GREEN, lw=1.2, rad=0.08)
    arr(ax, 11.84, 3.00, 12.35, 3.00, color=C_GREEN, lw=1.2)
    arr(ax, 11.84, 2.85, 12.35, 1.80, color=C_GREEN, lw=1.2, rad=-0.08)
    arr(ax, 11.84, 0.90, 12.35, 0.70, color="#0284C7", lw=1.2)

    out_pdf = os.path.join(FIG_DIR, "fig1_framework.pdf")
    out_png = os.path.join(FIG_DIR, "fig1_framework.png")
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved redesigned Nature/IEEE style fig1_framework.pdf & .png")


if __name__ == "__main__":
    build_fig1()
