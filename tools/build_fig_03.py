import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nbwrite import write, HEAD

C = [("markdown", r"""
# Figure 3 — reference-free selection

Each panel is a pool. Horizontal bars make the eight selection rules legible at single-column
width; the error bars are 95% paired-bootstrap intervals. D13 makes one denoising call, the
no-reference proxies make K calls, and MC-SURE makes 2K; those costs belong in the caption, not in
every tick label.

The descriptor is called D13 in the paper; `csv/arms.csv` still names the arm `Z13 1-NN routing`,
so the rename happens here, at display time, and no stored number is touched. The pool label is
also overridden locally: the paper writes `Specialist`, singular.

Reads `csv/arms.csv`. Style lives in `lib/style.py`.
"""), ("code", HEAD), ("code", r"""
from matplotlib.legend_handler import HandlerTuple

A = csv("arms")
NK = csv("main_routing").set_index("pool").n_candidates.to_dict()
ROUTER = "Z13 1-NN routing"                     # the key in the CSV; displayed as D13
ARMS = [ROUTER, "NIQE", "BRISQUE", "TOPIQ", "MUSIQ", "CLIP-IQA+", "ARNIQA", "MC-SURE"]
SHORT = {ROUTER: "D13 routing"}
PANEL = dict(LABEL, specialists_14="Specialist")    # the paper writes it singular
pools = [p for p in POOLS if p in set(A.pool)]

fig, axes = plt.subplots(2, 2, figsize=(style.WIDTH, 4.45), sharex=True, sharey=True)
axes = list(axes.flat)
xmin = A[A.arm.isin(ARMS)].lo.min() - 0.22
xmax = max(A[A.arm == "oracle"].gain.max(), A[A.arm.isin(ARMS)].hi.max()) + 0.22

for ax, pool in zip(axes, pools):
    d = A[A.pool == pool].set_index("arm")
    base = style.POOL_COLOR[pool]
    oracle = float(d.loc["oracle", "gain"])
    for i, arm in enumerate(ARMS):
        r = d.loc[arm]
        col = base if arm == ROUTER else style.GRID
        style.bar_ci_h(ax, i, r.gain, r.lo, r.hi, color=col)
    ax.axvline(oracle, color=style.MUTED, linewidth=0.8, linestyle=(0, (3, 2)), zorder=2)
    style.grid_x(ax)
    ax.set_yticks(range(len(ARMS)))
    ax.set_yticklabels([SHORT.get(a, a) for a in ARMS])
    ax.set_xlim(xmin, xmax); ax.set_ylim(len(ARMS) - 0.45, -0.55)
    style.title(ax, f"{PANEL[pool]}  (K = {NK[pool]})")
for ax in (axes[1], axes[3]):
    ax.tick_params(axis="y", labelleft=False)
# the routing bars are coloured by pool, so the D13 swatch is the four pool colours side by side
d13 = tuple(Patch(facecolor=style.POOL_COLOR[p], edgecolor="none") for p in pools)
handles = [d13,
           Patch(facecolor=style.GRID, edgecolor="none"),
           Line2D([], [], color=style.MUTED, linestyle=(0, (3, 2)))]
labels = ["D13 routing", "no-reference selection", "oracle"]
fig.legend(handles=handles, labels=labels, ncol=3, loc="lower center",
           bbox_to_anchor=(0.5, -0.015),
           handler_map={tuple: HandlerTuple(ndivide=None, pad=0.0)})
fig.supxlabel("PSNR gain over the best overall candidate (dB)", y=0.075)
fig.subplots_adjust(left=0.20, right=0.985, bottom=0.20, top=0.94, wspace=0.14, hspace=0.28)
style.save(fig, "fig3_arms")
"""), ("code", r"""
# the same information as a compact table, for the appendix
t = A.pivot_table(index="arm", columns="pool", values="gain", sort=False)
print(t.reindex(ARMS + ["oracle"]).rename(index=SHORT, columns=PANEL).to_string(float_format=lambda x: f"{x:7.3f}"))
""")]
write(C, "03_fig_arms.ipynb")
