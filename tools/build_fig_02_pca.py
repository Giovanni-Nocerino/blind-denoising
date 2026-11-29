"""Figure 2 of the manuscript: retrieval agreement, the descriptor space, and substitution loss.

    python tools/build_fig_02_pca.py        # from the bundle root or from tools/

One figure from three existing panels, all read from csv/ (nothing is recomputed):
    (a) share of images whose nearest neighbour under D13 has the same best candidate, against the
        permuted baseline (csv/decision_geometry.csv; the bars of notebooks/02_fig_geometry);
    (b) the descriptors of the discrete benchmark on their first two principal components, coloured
        by family, mixtures in grey behind them (csv/pca_families.csv, csv/pca_variance.csv; the
        PC1-PC2 view of notebooks/08_fig_pca);
    (c) substitution loss against descriptor distance for every ordered pair of conditions whose
        best candidates differ (csv/geometry_substitution*.csv; the scatter of 02_fig_geometry).

Writes figures/fig2_geometry-pca.{pdf,png}.
"""
from __future__ import annotations
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.legend_handler import HandlerTuple

FINAL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(FINAL); sys.path.insert(0, os.path.join(FINAL, "lib"))
import style                                                      # noqa: E402
style.apply()

csv = lambda n: pd.read_csv(os.path.join("csv", n + ".csv"))
POOLS = ["classical_11", "specialists_14", "sota_8", "mixed_best_18"]
NAME = {"classical_11": "Classical", "specialists_14": "Specialist", "sota_8": "Pretrained",
        "mixed_best_18": "Hybrid"}

# same palette and drawing order as tools/build_fig_08.py
FAMILIES = ["Gaussian", "Laplacian", "Uniform", "Poisson", "Speckle", "Impulse",
            "Correlated Gaussian", "Banding", "Anisotropic", "Annular"]
SHORT = {"Correlated Gaussian": "Corr. Gaussian"}
COL = {"Gaussian": "#1f77b4", "Laplacian": "#ff7f0e", "Uniform": "#2ca02c",
       "Poisson": "#d62728", "Speckle": "#9467bd", "Impulse": "#8c564b",
       "Correlated Gaussian": "#e377c2", "Banding": "#006d6f",
       "Anisotropic": "#bcbd22", "Annular": "#17becf"}
MIX, MIX_COL = "Mixtures", "#c2c2c2"

G, PR = csv("decision_geometry"), csv("geometry_substitution_pairs")
SU = csv("geometry_substitution").set_index("pool")
P = csv("pca_families")
EV = csv("pca_variance").set_index("component")["explained_variance"] * 100

fig = plt.figure(figsize=(style.WIDTH, 3.55))
outer = fig.add_gridspec(2, 1, height_ratios=[1.12, 1.0], hspace=0.42)
top = outer[0].subgridspec(1, 3, width_ratios=[1.30, 1.0, 0.36], wspace=0.30)
bottom = outer[1].subgridspec(1, 4, wspace=0.30)

# ------------------------------------------------------------------ (a) retrieval agreement
ax = fig.add_subplot(top[0])
w = 0.36
for i, pool in enumerate(POOLS):
    dec = G[(G.pool == pool) & (G.quantity == "B decision class")].iloc[0]
    per = G[(G.pool == pool) & (G.quantity == "permuted baseline")].iloc[0]
    style.bar_ci(ax, i - w / 2, per.value, per.lo, per.hi, color=style.GRID, width=w * 0.92)
    style.bar_ci(ax, i + w / 2, dec.value, dec.lo, dec.hi, color=style.POOL_COLOR[pool],
                 width=w * 0.92)
style.grid_y(ax, zero=False)
ax.set_xticks(range(len(POOLS)))
ax.set_xticklabels([NAME[p] for p in POOLS], fontsize=style.SIZE_SMALL)
ax.set_ylim(0, 1.0); ax.set_xlim(-0.6, len(POOLS) - 0.4)
ax.set_ylabel("share of images")
ax.tick_params(axis="y", labelsize=style.SIZE_SMALL - 0.5)
coloured = tuple(Patch(facecolor=style.POOL_COLOR[p], edgecolor="none") for p in POOLS)
ax.legend([coloured, Patch(facecolor=style.GRID, edgecolor="none")],
          ["same best candidate (D13)", "random assignment"],
          handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, ncol=2, loc="lower center",
          bbox_to_anchor=(0.5, 0.99), fontsize=style.SIZE_SMALL - 0.5, handlelength=2.2,
          columnspacing=1.0, frameon=False, borderpad=0.1)

# ------------------------------------------------------------------ (b) descriptor space
ax = fig.add_subplot(top[1])
spread = {f: float(np.linalg.norm(P.loc[P.family == f, ["pc1", "pc2", "pc3"]].values
                                  - P.loc[P.family == f, ["pc1", "pc2", "pc3"]].values.mean(0),
                                  axis=1).mean()) for f in FAMILIES}
m = P.family == MIX
ax.scatter(P.pc1[m], P.pc2[m], s=0.6, c=MIX_COL, alpha=.45, lw=0, zorder=1, rasterized=True)
for k, f in enumerate(sorted(FAMILIES, key=lambda f: -spread[f])):
    s = P.family == f
    ax.scatter(P.pc1[s], P.pc2[s], s=0.6, c=[COL[f]], alpha=.65, lw=0, zorder=2 + k,
               rasterized=True)
ax.set_xlabel(f"PC1 ({EV['PC1']:.0f}%)", fontsize=style.SIZE_SMALL)
ax.set_ylabel(f"PC2 ({EV['PC2']:.0f}%)", fontsize=style.SIZE_SMALL)
ax.tick_params(labelsize=style.SIZE_SMALL - 0.5)
style.grid_y(ax, zero=False)
keys = [Line2D([], [], marker="o", ls="", ms=3.0, color=COL[f], label=SHORT.get(f, f))
        for f in FAMILIES]
keys.append(Line2D([], [], marker="o", ls="", ms=3.0, color=MIX_COL, label=MIX))
ax.legend(handles=keys, loc="upper left", bbox_to_anchor=(1.02, 1.02), frameon=False,
          fontsize=style.SIZE_SMALL - 1.0, handletextpad=0.2, labelspacing=0.32,
          borderaxespad=0)

# ------------------------------------------------------------------ (c) substitution loss
ymax = 21.0                      # room above the densest points for the rho / n line
xmax = PR.distance.max() * 1.03
axes = [fig.add_subplot(bottom[i]) for i in range(len(POOLS))]
for ax, pool in zip(axes, POOLS):
    d = PR[(PR.pool == pool) & ~PR.shares_candidate]
    ax.scatter(d.distance, d.substitution_db, s=2.4, color=style.POOL_COLOR[pool], alpha=0.55,
               linewidths=0, zorder=3, rasterized=True)
    style.grid_y(ax, zero=False)
    style.title(ax, NAME[pool])
    r = SU.loc[pool]
    ax.text(0.04, 0.96, f"$\\rho$ = {r.rho_nonzero:.2f}   n = {int(r.n_nonzero)}",
            transform=ax.transAxes, ha="left", va="top", fontsize=style.SIZE_SMALL - 0.5,
            color=style.INK)
    ax.set_ylim(-0.4, ymax); ax.set_yticks([0, 5, 10, 15, 20])
    ax.set_xlim(-0.3, xmax); ax.set_xticks([0, 5])
    ax.tick_params(labelsize=style.SIZE_SMALL - 0.5)
for ax in axes[1:]:
    ax.tick_params(axis="y", labelleft=False)
axes[0].set_ylabel("substitution loss (dB)")
fig.supxlabel("descriptor distance between the two conditions", fontsize=style.SIZE, y=0.005)

for label, y in (("(a)", 0.985), ("(c)", 0.47)):
    fig.text(0.005, y, label, fontsize=style.SIZE, fontweight="bold", va="top")
fig.text(0.505, 0.985, "(b)", fontsize=style.SIZE, fontweight="bold", va="top")
fig.subplots_adjust(left=0.09, right=0.99, bottom=0.10, top=0.95)
style.save(fig, "fig2_geometry-pca")
