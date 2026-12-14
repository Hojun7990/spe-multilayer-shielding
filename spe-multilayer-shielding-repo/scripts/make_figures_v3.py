# -*- coding: utf-8 -*-
"""Figures v3 for the JASE manuscript (integrates T18v 10/10 stratified independent TOST & T18 results)."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyBboxPatch
from matplotlib.lines import Line2D

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "Times New Roman",
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "legend.frameon": False,
    "savefig.dpi": 600,
})
CW = 8.0 / 2.54  # column width in inches (~3.15 in)

# Verification cells (No., gamma1, Rb[GV], A[g/cm2], type)
cells = [
    (1, -0.50, 3.000, 10, "hard"),
    (2, -0.50, 3.000, 20, "hard"),
    (3, 1.50, 1.845, 10, "hard"),
    (4, 1.50, 1.845, 20, "hard"),
    (5, 2.50, 3.000, 10, "hard"),
    (6, 2.50, 3.000, 20, "hard"),
    (7, 1.00, 0.430, 10, "bnd"),
    (8, 1.00, 0.698, 20, "bnd"),
    (9, 2.50, 1.135, 10, "bnd"),
    (10, 2.50, 1.135, 20, "bnd"),
]

# Family gain |G_F| [%] with 90% CI (T17b 10-rep subset)
GF = {
    1: (13.2, 12.7, 13.7), 2: (25.0, 24.6, 25.5), 3: (14.9, 11.9, 18.0), 4: (29.0, 27.5, 30.6),
    5: (24.5, 21.3, 27.7), 6: (18.5, 9.7, 27.3), 7: (33.6, 27.4, 39.9), 8: (14.1, 9.7, 18.4),
    9: (33.2, 26.1, 40.2), 10: (44.4, 36.9, 51.9),
}

# Independent stratified layout gain G_L [%] with 90% Welch CI (T18v, 10 independent reps)
GL_V = {
    1: (2.06, 1.23, 2.88), 2: (0.93, -0.11, 1.97), 3: (2.03, 0.72, 3.33), 4: (0.58, -1.00, 2.16),
    5: (1.05, -0.55, 2.65), 6: (0.34, -1.94, 2.61), 7: (5.83, 3.71, 7.95), 8: (4.07, 0.23, 7.92),
    9: (2.45, 0.98, 3.92), 10: (3.19, 1.16, 5.22),
}

# Mixed H-outer + W/Al-inner penalty [%] vs #1 with 90% Welch CI (T18v)
MIX_V = {
    1: (8.79, 7.62, 9.95), 2: (17.27, 15.55, 18.99), 3: (18.59, 17.17, 20.02), 4: (26.13, 23.87, 28.39),
    5: (19.52, 17.86, 21.18), 6: (28.22, 25.54, 30.90), 7: (41.69, 38.99, 44.39), 8: (39.58, 35.33, 43.83),
    9: (28.56, 26.99, 30.13), 10: (19.08, 16.39, 21.77),
}

DELTA = 10.0


def fig1():
    fig = plt.figure(figsize=(CW, CW * 1.48))
    # (a) geometry
    ax = fig.add_axes([0.01, 0.655, 0.98, 0.335])
    ax.set_xlim(-3, 100)
    ax.set_ylim(-14, 43)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.plot([5, 5], [3, 33], color="k", lw=1.6)
    for y in np.linspace(6, 30, 5):
        for ang in (-40, 0, 40):
            dx = 6 * np.cos(np.radians(ang)); dy = 6 * np.sin(np.radians(ang))
            ax.annotate("", xy=(5 + dx, y + dy), xytext=(5, y),
                        arrowprops=dict(arrowstyle="-|>", lw=0.45, color="0.35", mutation_scale=4))
    ax.text(-1, -10.5, "Planar source 1 m × 1 m, cos-law\n(mean launch cos$\\theta$ = 2/3)",
            ha="left", va="center", fontsize=5.8)
    ax.add_patch(Rectangle((14, 3), 4, 30, fc="#9ecae1", ec="k", lw=0.6))
    ax.add_patch(Rectangle((18, 3), 4, 30, fc="#fdd0a2", ec="k", lw=0.6))
    ax.text(18, 35, "Multilayer slab\n(10, 20 g/cm$^2$)", ha="center", va="bottom", fontsize=5.8)
    ax.text(16, 18, "outer", rotation=90, ha="center", va="center", fontsize=5.5)
    ax.text(20, 18, "inner", rotation=90, ha="center", va="center", fontsize=5.5)
    ax.annotate("", xy=(13.8, 0), xytext=(5.2, 0), arrowprops=dict(arrowstyle="<->", lw=0.45))
    ax.text(9.5, -1.0, "2 cm", ha="center", va="top", fontsize=5.5)
    ax.add_patch(Circle((47, 18), 15, fc="#c7e9c0", ec="k", lw=0.6))
    ax.text(47, 18, "Water sphere\nr = 15 cm", ha="center", va="center", fontsize=6.5)
    ax.annotate("", xy=(32, 0), xytext=(22.2, 0), arrowprops=dict(arrowstyle="<->", lw=0.45))
    ax.text(27, -1.0, "10 cm", ha="center", va="top", fontsize=5.5)
    ax.plot([68, 68], [-13, 41], color="0.6", lw=0.5, ls="--")
    ax.add_patch(Rectangle((76, 3), 16, 30, fc="#e5f5e0", ec="k", lw=0.6))
    for z in (77.0, 78.5, 81.0, 86.0):
        ax.plot([z, z], [3, 33], color="0.45", lw=0.4, ls=":")
    ax.add_patch(Rectangle((76, 3), 0.7, 30, fc="#e34a33", ec="none"))
    ax.text(84, 35, "Slab phantom (30 cm)\n(normal incidence)", ha="center", va="bottom", fontsize=5.6)
    ax.text(84, -4, "depth bins; 0–1 mm bin\ncompared with OLTARIS", ha="center", va="top", fontsize=5.6)
    ax.text(99, -13.5, "(not to scale)", ha="right", va="bottom", fontsize=5.2, color="0.4")
    ax.text(-2.5, 42, "(a)", fontsize=8, fontweight="bold", va="top")

    # (b) hardness grid
    ax = fig.add_axes([0.15, 0.16, 0.81, 0.44])
    g1 = np.arange(-0.5, 3.51, 0.5)
    rb = np.geomspace(0.1, 3.0, 8)
    G, R = np.meshgrid(g1, rb)
    ax.scatter(G.ravel(), R.ravel(), s=11, marker="s", facecolor="none", edgecolor="0.58", lw=0.5)
    off = {10: -0.12, 20: 0.12}
    for no, a, b, A, typ in cells:
        mk = "o" if typ == "hard" else "^"
        col = "#08519c" if A == 10 else "#cb181d"
        ax.scatter(a + off[A], b, s=26, marker=mk, color=col, edgecolor="k", lw=0.4, zorder=3)
        dx = -0.04 if A == 10 else 0.04
        ha = "right" if A == 10 else "left"
        if no in (1, 2):
            ax.text(a + off[A], b * 1.25, str(no), fontsize=6, ha="center", va="bottom")
        else:
            ax.text(a + off[A] + dx, b * 1.15, str(no), fontsize=6, ha=ha, va="bottom")
    ax.set_yscale("log")
    ax.set_xlim(-0.85, 3.85)
    ax.set_ylim(0.075, 5.4)
    ax.set_xlabel("Low-rigidity spectral index $\\gamma_1$")
    ax.set_ylabel("Break rigidity $R_b$ (GV)")
    ax.set_yticks([0.1, 0.2, 0.5, 1, 2, 3])
    ax.set_yticklabels(["0.1", "0.2", "0.5", "1", "2", "3"])
    handles = [
        Line2D([], [], marker="s", ls="", mfc="none", mec="0.58", ms=4, label="Grid (72 spectral pts)"),
        Line2D([], [], marker="o", ls="", color="0.5", mec="k", ms=4.3, label="Hard cell"),
        Line2D([], [], marker="^", ls="", color="0.5", mec="k", ms=4.3, label="Boundary-adjacent"),
        Line2D([], [], marker="s", ls="", color="#08519c", ms=4.3, label="10 g/cm$^2$"),
        Line2D([], [], marker="s", ls="", color="#cb181d", ms=4.3, label="20 g/cm$^2$"),
    ]
    fig.legend(handles=handles, loc="lower center", fontsize=5.9, ncol=3,
               columnspacing=0.7, handletextpad=0.3, labelspacing=0.3,
               bbox_to_anchor=(0.53, 0.005))
    fig.text(0.02, 0.615, "(b)", fontsize=8, fontweight="bold")
    fig.savefig(os.path.join(OUT, "Fig1_geometry_grid_v3.png"))
    plt.close(fig)


def fig2():
    labels = ["Al", "HDPE", "HDPE–B$_4$C"]
    gle05 = [(1.048, 0.009), (1.078, 0.010), (1.059, 0.010)]
    gle10 = [(1.007, 0.017), (1.067, 0.022), (1.018, 0.020)]
    fig, ax = plt.subplots(figsize=(CW, CW * 0.62))
    x = np.arange(3)
    ax.axhspan(0.8, 1.25, color="0.92", zorder=0)
    ax.axhline(1.0, color="k", lw=0.5, ls="--")
    ax.errorbar(x - 0.1, [v for v, s in gle05], yerr=[s for v, s in gle05], fmt="o", ms=4,
                color="#08519c", capsize=2, lw=0.7, label="GLE05")
    ax.errorbar(x + 0.1, [v for v, s in gle10], yerr=[s for v, s in gle10], fmt="s", ms=4,
                color="#cb181d", capsize=2, lw=0.7, label="GLE10")
    ax.axhline(1.053, color="0.3", lw=0.6, ls=":")
    ax.text(2.85, 1.064, "median 1.053", fontsize=6, va="bottom", ha="right")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.5, 2.95)
    ax.set_ylim(0.70, 1.35)
    ax.set_ylabel("OLTARIS / Geant4 dose ratio")
    ax.text(-0.45, 1.24, "Pre-specified acceptance band 0.80–1.25", fontsize=6, va="top")
    ax.legend(loc="lower right", fontsize=6.5, ncol=2)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, "Fig2_oltaris_depth_v3.png"))
    plt.close(fig)


def fig3():
    deltas = ["5%", "10%", "20%"]
    # (a) T17b 40 adjacent-rank pairs; (b) T18v independent stratified 10 first-second pairs
    all40 = {"eq": [14, 23, 32], "pa": [21, 13, 7], "sg": [5, 4, 1]}
    top2_v = {"eq": [7, 10, 10], "pa": [3, 0, 0], "sg": [0, 0, 0]}
    fig, axes = plt.subplots(1, 2, figsize=(CW, CW * 0.68), sharey=False,
                             gridspec_kw=dict(wspace=0.34))
    cols = {"eq": "#41ab5d", "pa": "#d9d9d9", "sg": "#ef3b2c"}
    names = {"eq": "Equivalent", "pa": "Inconclusive", "sg": "Different (> $\\delta$)"}
    for ax, dat, ttl, ymax in ((axes[0], all40, "(a) 40 adjacent pairs (T17b)", 40),
                               (axes[1], top2_v, "(b) 10 1st–2nd pairs (indep.)", 10)):
        x = np.arange(3)
        bottom = np.zeros(3)
        for k in ("eq", "pa", "sg"):
            v = np.array(dat[k])
            ax.bar(x, v, 0.58, bottom=bottom, color=cols[k], edgecolor="k", lw=0.4, label=names[k])
            for xi, vi, bi in zip(x, v, bottom):
                if vi > 0 and vi / ymax >= 0.06:
                    ax.text(xi, bi + vi / 2, str(vi), ha="center", va="center", fontsize=6)
                elif vi > 0:
                    ax.text(xi, bi + vi + ymax * 0.018, str(vi), ha="center", va="bottom", fontsize=6)
            bottom += v
        ax.set_xticks(x)
        ax.set_xticklabels(deltas)
        ax.set_xlabel("Equivalence margin $\\delta$")
        ax.set_ylim(0, ymax * 1.12)
        ax.set_yticks(np.arange(0, ymax + 1, 10 if ymax == 40 else 2))
        ax.set_title(ttl, fontsize=6.7)
    axes[0].set_ylabel("Number of pairs")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=6.5, bbox_to_anchor=(0.52, -0.01))
    fig.subplots_adjust(left=0.12, right=0.98, top=0.90, bottom=0.26, wspace=0.34)
    fig.savefig(os.path.join(OUT, "Fig3_tost_delta_v3.png"))
    plt.close(fig)


def fig4():
    fig, ax = plt.subplots(figsize=(CW, CW * 0.98))
    fig.subplots_adjust(left=0.14, right=0.97, top=0.97, bottom=0.25)
    # Equivalence strip (-delta, +delta)
    ax.axvspan(-DELTA, DELTA, ymin=0, ymax=1, color="#eff3ff", zorder=0)
    ax.axvline(0.0, color="0.75", lw=0.45, ls=":")
    ax.axvline(DELTA, color="k", lw=0.65, ls="--")
    ax.axhline(DELTA, color="k", lw=0.65, ls="--")
    ax.plot([-5, 52], [-5, 52], color="0.6", lw=0.5, ls=":")

    # Secondary comparison: mixed H-outer + W/Al-inner penalty (faint open diamonds + errorbars)
    for no, *_ in cells:
        mx, mxl, mxu = MIX_V[no]
        y, yl, yu = GF[no]
        col = "#08519c" if dict((c[0], c[3]) for c in cells)[no] == 10 else "#cb181d"
        ax.errorbar(mx, y, xerr=[[mx - mxl], [mxu - mx]], fmt="none",
                    ecolor="0.55", elinewidth=0.5, capsize=1.2, alpha=0.65, zorder=1)
        ax.scatter(mx, y, s=18, marker="D", facecolor="white", edgecolor=col, lw=0.65, alpha=0.75, zorder=2)

    # Primary points: independent stratified G_L (all 10 proven immaterial < delta!)
    for no, *_ in cells:
        x, xl, xu = GL_V[no]
        y, yl, yu = GF[no]
        col = "#08519c" if dict((c[0], c[3]) for c in cells)[no] == 10 else "#cb181d"
        ax.errorbar(x, y, xerr=[[x - xl], [xu - x]], yerr=[[y - yl], [yu - y]], fmt="none",
                    ecolor=col, elinewidth=0.65, capsize=1.5, alpha=0.85, zorder=3)
        typ = dict((c[0], c[4]) for c in cells)[no]
        mk = "o" if typ == "hard" else "^"
        ax.scatter(x, y, s=28, marker=mk, facecolor=col, edgecolor="k", lw=0.45, zorder=4)

    # Carefully placed non-overlapping cell labels for all 10 G_L points
    label_pos = {
        1: (-2.8, 11.8, "right", True),
        2: (-2.8, 25.0, "right", True),
        3: (6.2, 17.5, "left", True),
        4: (-2.8, 29.8, "right", True),
        5: (5.6, 23.0, "left", True),
        6: (-2.8, 19.2, "right", True),
        7: (7.5, 41.2, "center", True),
        8: (5.5, 6.8, "center", True),
        9: (-2.8, 35.8, "right", True),
        10: (-2.8, 45.8, "right", True),
    }
    for no, (tx, ty, ha, use_line) in label_pos.items():
        x, *_ = GL_V[no]
        y, *_ = GF[no]
        if use_line:
            ax.annotate(str(no), xy=(x, y), xytext=(tx, ty), fontsize=6.1, color="k",
                        ha=ha, va="center",
                        arrowprops=dict(arrowstyle="-", lw=0.4, color="0.45", shrinkA=1.2, shrinkB=3.0))
        else:
            ax.text(tx, ty, str(no), fontsize=6.1, color="k", ha=ha, va="center")

    ax.set_xlim(-6.5, 48)
    ax.set_ylim(0, 60)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_yticks([0, 10, 20, 30, 40, 50])
    ax.set_xlabel("Dose increase vs. 1st (%): $G_L$ (filled) / H+W,Al inner (open)")
    ax.set_ylabel("Family gain $|G_F|$ (%)")
    ax.text(1.8, 58.6, "layout immaterial\n(10/10 proven < $\\delta$)", fontsize=5.6, va="top", ha="center")
    ax.text(28.5, 58.6, "H-outer + W/Al-inner\n(+8.8% to +41.7%)", fontsize=5.6, va="top", ha="center", color="0.3")
    ax.text(47.0, DELTA + 0.9, "$\\delta$ = 10%", fontsize=5.9, ha="right", va="bottom")
    handles = [
        Line2D([], [], marker="o", ls="", mfc="0.35", mec="k", ms=4.2, label="Hard cell ($G_L$)"),
        Line2D([], [], marker="^", ls="", mfc="0.35", mec="k", ms=4.2, label="Boundary ($G_L$)"),
        Line2D([], [], marker="D", ls="", mfc="white", mec="0.35", ms=4.0, label="H+W/Al inner"),
        Line2D([], [], marker="s", ls="", color="#08519c", ms=4.0, label="10 g/cm$^2$"),
        Line2D([], [], marker="s", ls="", color="#cb181d", ms=4.0, label="20 g/cm$^2$"),
    ]
    fig.legend(handles=handles, loc="lower center", fontsize=5.9, ncol=3, columnspacing=0.75,
               handletextpad=0.3, labelspacing=0.3, bbox_to_anchor=(0.53, 0.0))
    fig.savefig(os.path.join(OUT, "Fig4_decision_plane_v3.png"))
    plt.close(fig)


def fig5():
    fig, ax = plt.subplots(figsize=(CW, CW * 1.08))
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    ax.set_xlim(0, 100)
    ax.set_ylim(2, 106)
    ax.axis("off")
    boxes = [
        ("(1) Spectrum characterization\nfit a Band function to the SPE: $\\gamma_1$, $R_b$", 98, 9.5),
        ("(2) Areal-density budget\nfrom the mass allocation (g/cm$^2$)", 83, 9.5),
        ("(3) Inside the verified range?\n$\\gamma_1$ −0.5 to +2.5, $R_b$ 0.43–3.0 GV,\n10–20 g/cm$^2$", 67, 12),
        ("(4) Family selection\npure hydrogen-rich shield (HDPE, LiH)\n13–44% reduction; avoid high-Z inner layers", 49, 12.5),
        ("(5) Layout decision\norder and split by structure, thermal,\nmanufacturing and cost (10/10 cells\nproven equivalent within $\\delta$ = 10%)", 30, 14.5),
        ("(6) Detailed-design check\nmission geometry and fluence\n(e.g., OLTARIS, Monte Carlo)", 11, 12),
    ]
    fcs = ["#deebf7", "#deebf7", "#fff7bc", "#c7e9c0", "#f0f0f0", "#fde0dd"]
    X0, W = 10, 57
    XC = X0 + W / 2
    for (txt, y, h), fc in zip(boxes, fcs):
        ax.add_patch(FancyBboxPatch((X0, y - h / 2), W, h, boxstyle="round,pad=0.5,rounding_size=1.5",
                                    fc=fc, ec="k", lw=0.6))
        ax.text(XC, y, txt, ha="center", va="center", fontsize=6.0, linespacing=1.15)
    for i in range(len(boxes) - 1):
        y0 = boxes[i][1] - boxes[i][2] / 2 - 0.5
        y1 = boxes[i + 1][1] + boxes[i + 1][2] / 2 + 0.5
        ax.annotate("", xy=(XC, y1), xytext=(XC, y0),
                    arrowprops=dict(arrowstyle="-|>", lw=0.6, mutation_scale=7))
    ax.text(XC + 1.5, (boxes[2][1] - 6 + boxes[3][1] + 6.25) / 2, "yes", fontsize=6.2, va="center")
    xr = X0 + W + 0.5
    xl = 76
    ax.plot([xr, xl], [boxes[2][1], boxes[2][1]], color="k", lw=0.6)
    ax.plot([xl, xl], [boxes[2][1], boxes[5][1]], color="k", lw=0.6)
    ax.annotate("", xy=(xr, boxes[5][1]), xytext=(xl, boxes[5][1]),
                arrowprops=dict(arrowstyle="-|>", lw=0.6, mutation_scale=7))
    ax.text(xl + 1.5, (boxes[2][1] + boxes[5][1]) / 2,
            "no:\ndo not use\nthis criterion;\ngo directly to\ntransport\ncalculation",
            fontsize=5.9, ha="left", va="center", linespacing=1.15)
    ax.plot([5.5, 5.5], [boxes[0][1] + 5, boxes[3][1] - 6.25], color="#08519c", lw=1.2)
    ax.text(4.0, (boxes[0][1] + boxes[3][1]) / 2, "Answered by this study", rotation=90, fontsize=5.8,
            ha="right", va="center", color="#08519c")
    ax.plot([5.5, 5.5], [boxes[4][1] + 7.25, boxes[4][1] - 7.25], color="#525252", lw=1.2)
    ax.text(4.0, boxes[4][1], "Non-dose criteria", rotation=90, fontsize=5.6,
            ha="right", va="center", color="#525252")
    ax.plot([5.5, 5.5], [boxes[5][1] + 6, boxes[5][1] - 6], color="#cb181d", lw=1.2)
    ax.text(4.0, boxes[5][1], "Phase B and later", rotation=90, fontsize=5.8,
            ha="right", va="center", color="#cb181d")
    fig.savefig(os.path.join(OUT, "Fig5_procedure_v3.png"))
    plt.close(fig)


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); fig5()
    print("saved v3 figures to", OUT)
