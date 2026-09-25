import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nbwrite import write, HEAD

write([("markdown", r"""
# Figure 8 — the descriptor space by noise family

Every cell of the discrete benchmark, projected on the first three principal components of the
standardized \Dxiii coordinates: ten content domains x forty conditions x thirty photographs.
All forty conditions are shown, the fourteen used for calibration and the twenty-six held out.

Three versions are written, differing only in how the mixtures are drawn.

* **in front** — the mixtures on top, in grey. Nearly every mixture lands on a primitive, so
  drawing them underneath makes them invisible; grey keeps them subordinate to the colours while
  still showing where they sit.
* **behind** — the mixtures under the primitives, which is the reading that shows the separation
  between the primitive types most cleanly.
* **no mixtures** — the twenty-six primitive conditions alone.

That the mixtures occupy no region of their own, but fall among the families they are built from,
is the point of the figure rather than a defect of it.

Reads `csv/pca_families.csv` and `csv/pca_variance.csv`, written by `tools/pca_families.py`.
"""), ("code", HEAD), ("code", r"""
P = csv("pca_families")
EV = csv("pca_variance").set_index("component")["explained_variance"] * 100
MIX = "Mixtures"
ORDER = ["Gaussian", "Laplacian", "Uniform", "Poisson", "Speckle", "Impulse",
         "Correlated Gaussian", "Banding", "Anisotropic", "Annular"]

#: Explicit palette. Not a colormap by index: matplotlib's tab10 has grey in slot 7, which would
#: collide with the grey reserved for the mixtures. No family is grey; grey means mixtures only.
COL = {"Gaussian": "#1f77b4", "Laplacian": "#ff7f0e", "Uniform": "#2ca02c",
       "Poisson": "#d62728", "Speckle": "#9467bd", "Impulse": "#8c564b",
       "Correlated Gaussian": "#e377c2", "Banding": "#006d6f",
       "Anisotropic": "#bcbd22", "Annular": "#17becf"}
MIX_COL = "#c2c2c2"

XY = [("pc1", "pc2"), ("pc1", "pc3"), ("pc2", "pc3")]
#: Widest family first, most compact last. The compact ones share a small dense region and vanish
#: under anything drawn over them, which is the same problem the mixtures cause.
spread = {f: float(np.linalg.norm(P.loc[P.family == f, ["pc1", "pc2", "pc3"]].values
                                  - P.loc[P.family == f, ["pc1", "pc2", "pc3"]].values.mean(0),
                                  axis=1).mean()) for f in ORDER}
DRAW = sorted(ORDER, key=lambda f: -spread[f])


#: mix: None (primitives only), "back" (under the colours), or "front" (over them).
def pca_panel(mix, name):
    fig, axes = plt.subplots(1, 3, figsize=(style.WIDTH, 2.4))
    m = P.family == MIX
    for ax, (u, v) in zip(axes, XY):
        if mix == "back":
            ax.scatter(P[u][m], P[v][m], s=0.7, c=MIX_COL, alpha=.40, lw=0, zorder=1)
        for k, f in enumerate(DRAW):
            s = P.family == f
            ax.scatter(P[u][s], P[v][s], s=0.7, c=[COL[f]], alpha=.65, lw=0, zorder=2 + k)
        if mix == "front":
            ax.scatter(P[u][m], P[v][m], s=0.7, c=MIX_COL, alpha=.38, lw=0, zorder=50)
        ax.set_xlabel(f"{u.upper()} ({EV[u.upper()]:.1f}%)", fontsize=style.SIZE_SMALL)
        ax.set_ylabel(f"{v.upper()} ({EV[v.upper()]:.1f}%)", fontsize=style.SIZE_SMALL)
        ax.tick_params(labelsize=style.SIZE_SMALL - 1.0)
        style.grid_y(ax, zero=False)
    keys = [Line2D([], [], marker="o", ls="", ms=3.2, color=COL[f], label=f) for f in ORDER]
    if mix:
        keys.append(Line2D([], [], marker="o", ls="", ms=3.2, color=MIX_COL, label=MIX))
    fig.legend(handles=keys, ncol=6, loc="lower center", bbox_to_anchor=(0.5, 0.0),
               frameon=False, fontsize=style.SIZE_SMALL - 1.0, handletextpad=0.3,
               columnspacing=1.0)
    fig.subplots_adjust(left=0.085, right=0.995, top=0.97, bottom=0.30, wspace=0.42)
    style.save(fig, name)


pca_panel("front", "fig8_pca_families")
pca_panel("back",  "fig8b_pca_families_behind")
pca_panel(None,    "fig8c_pca_families_no_mixtures")

n_mix = int((P.family == MIX).sum())
print(f"{len(P):,} cells | {n_mix:,} mixture, {len(P) - n_mix:,} primitive")
""")], "08_fig_pca.ipynb")
