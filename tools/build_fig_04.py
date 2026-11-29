import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nbwrite import write, HEAD

C = [("markdown", r"""
# Figure 4 — where the gain comes from

Replaces the ablation section. Left: the 26 held-out conditions cut two ways at once, primitive
against mixture and impulse against everything else. Right: by degradation family, gain against the
headroom that family offers. Reads `csv/decomposition_blocks.csv` and `csv/per_family.csv`.
"""), ("code", HEAD), ("code", r"""
#: Panel order and display names follow the tables: Classical, Specialist, Hybrid,
#: Pretrained. Matching on the pool KEY, so the rename cannot empty a selection.
ORDER = ["classical_11", "specialists_14", "mixed_best_18", "sota_8"]
PANEL = dict(LABEL, specialists_14="Specialist", sota_8="Pretrained")

#: Shared legend for the figure below.
handles = [Line2D([], [], color=style.INK, marker="o", linestyle="-", markersize=4,
                  label="routing gain, 95% CI"),
           Patch(facecolor=style.BAND, edgecolor="none", label="oracle gap")]
"""), ("code", r"""
F = csv("per_family")
FAM = ["impulse", "banding", "correlated", "annular", "signal-dep", "anisotropic",
       "additive", "mixture"]
FAM = [f for f in FAM if f in set(F.family)]
pools = [p for p in ORDER if p in set(F.pool)]

fig, axes = plt.subplots(2, 2, figsize=(style.WIDTH, 4.65), sharey=True)
axes = list(axes.flat)
for ax, pool in zip(axes, pools):
    d = F[F.pool == pool].set_index("family")
    st = style.pool_style(pool)
    for i, fam in enumerate(FAM):
        y = len(FAM) - 1 - i
        r = d.loc[fam]
        style.band(ax, y, 0.0, r.headroom, height=0.6)
        style.dot_ci(ax, y, r.gain, r.lo, r.hi, color=st["color"], marker=st["marker"], size=3.8)
    style.grid_x(ax)
    ax.set_yticks(range(len(FAM))); ax.set_yticklabels(FAM[::-1])
    ax.set_ylim(-0.6, len(FAM) - 0.4)
    ax.set_xscale("symlog", linthresh=1.0, linscale=0.8)
    ax.set_xlim(-2.5, 20)
    ax.set_xticks([-1, 0, 1, 5, 15]); ax.set_xticklabels(["-1", "0", "1", "5", "15"])
    style.title(ax, PANEL[pool])
for ax in (axes[1], axes[3]):
    ax.tick_params(axis="y", labelleft=False)
fig.supxlabel("gain over the best overall denoiser (dB), symmetric-log scale",
              fontsize=style.SIZE, y=0.07)
fig.legend(handles=handles, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.01))
fig.subplots_adjust(left=0.19, right=0.985, bottom=0.19, top=0.95, wspace=0.15, hspace=0.31)
style.save(fig, "fig4b_families")
""")]
write(C, "04_fig_decomposition.ipynb")
