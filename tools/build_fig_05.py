import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nbwrite import write, HEAD

C = [("markdown", r"""
# Figure 5 — severities inside and outside the calibrated range

One panel per pool, one row per split. The band is the oracle gap available at that split, the dot
is the realised routing gain with its interval, and E3 is stated in the panel title.

`WITH_E3` decides whether E3 also gets its own panel on the right. It is off: the right panel
repeats three numbers that the panel titles already carry, and the left panel is the part that
argues something. Setting it to True restores the two-panel layout, and E3 then moves out of the
titles and into the right panel - the number is never lost either way.

The pool names in the stored tables are the ones the assembly module froze (Operators, Pretrained);
the paper writes Classical and General-purpose, so `PAPER` renames them at display time and no
stored value is touched.

Reads `csv/parametric_splits.csv`.
"""), ("code", HEAD), ("code", r"""
P = csv("parametric_splits")
WITH_E3 = False                      # True restores the right-hand E3 panel
TB = ["Operators", "Pretrained", "Hybrid"]
PAPER = {"Operators": "Classical", "Pretrained": "General-purpose", "Hybrid": "Hybrid"}
TBC = {"Operators": "classical_11", "Pretrained": "sota_8", "Hybrid": "mixed_best_18"}
ROWS = [("S1", "S1  interpolation"), ("S2", "S2  extrapolation up"),
        ("S3", "S3  extrapolation down")]

def panel(protocol, name, include_e3=False):
    d0 = P[P.protocol == protocol]
    if include_e3:
        fig = plt.figure(figsize=(style.WIDTH * 1.32, len(TB) * 1.15 + 0.95))
        grid = fig.add_gridspec(len(TB), 2, width_ratios=[4.7, 1.35], hspace=0.45, wspace=0.36)
        axes = [fig.add_subplot(grid[i, 0]) for i in range(len(TB))]
        ax_e3 = fig.add_subplot(grid[:, 1])
    else:
        fig, axes = plt.subplots(len(TB), 1, figsize=(style.WIDTH, len(TB) * 1.15 + 0.95), sharex=True)
        axes = list(np.atleast_1d(axes))
    hi = d0[d0.split.isin([s for s, _ in ROWS])].headroom.max() * 1.12
    for ax, tb in zip(axes, TB):
        d = d0[d0.toolbox == tb].set_index("split")
        st = style.pool_style(TBC[tb])
        for i, (s, lab) in enumerate(ROWS):
            y = len(ROWS) - 1 - i
            r = d.loc[s]
            style.band(ax, y, 0.0, r.headroom, height=0.62)
            style.dot_ci(ax, y, r.gain, r.lo, r.hi, color=st["color"], marker=st["marker"])
            ax.text(hi * 0.99, y, f"{100 * r.recovered:.0f}%", ha="right", va="center",
                    fontsize=style.SIZE_SMALL, color=style.MUTED)
        e3 = d.loc["E3"]
        style.grid_x(ax)
        ax.set_yticks(range(len(ROWS))); ax.set_yticklabels([l for _, l in ROWS][::-1])
        ax.set_ylim(-0.6, len(ROWS) - 0.4); ax.set_xlim(-0.15, hi)
        style.title(ax, PAPER[tb], None if include_e3 else
                    f"E3 = {e3.gain:+.3f} dB  [{e3.lo:+.3f}, {e3.hi:+.3f}]")
        if ax is axes[-1]:
            # below the last row, not above the first: the strip above the first panel already
            # carries the panel title on the left and the E3 note on the right, and the E3 note
            # is long enough to reach the word.
            ax.text(hi * 0.99, -0.45, "recovered", ha="right", va="center",
                    fontsize=style.SIZE_SMALL, color=style.MUTED, style="italic")
    axes[-1].set_xlabel("PSNR gain over the best overall denoiser (dB)")
    if include_e3:
        e3 = d0[d0.split == "E3"]
        for i, tb in enumerate(TB):
            r = e3[e3.toolbox == tb].iloc[0]
            style.bar_ci_h(ax_e3, len(TB) - 1 - i, r.gain, r.lo, r.hi,
                           color=style.POOL_COLOR[TBC[tb]], height=0.56)
        style.grid_x(ax_e3)
        ax_e3.set_yticks(range(len(TB)))
        ax_e3.set_yticklabels([PAPER[t] for t in TB][::-1])
        ax_e3.set_ylim(-0.55, len(TB) - 0.45)
        ax_e3.set_xlim(-0.03, max(e3.hi) * 1.12)
        ax_e3.set_xlabel("E3 (dB)")
        style.title(ax_e3, "S1 minus mean of S2 and S3")
    handles = [Line2D([], [], color=style.INK, marker="o", linestyle="-", markersize=4,
                      label="routing gain, 95% CI"),
               Patch(facecolor=style.BAND, edgecolor="none", label="oracle gap")]
    fig.legend(handles=handles, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.02))
    if include_e3:
        fig.subplots_adjust(left=0.10, right=0.985, bottom=0.13, top=0.96)
    else:
        fig.subplots_adjust(hspace=0.45)
    style.save(fig, name)

panel("unified", "fig5_parametric_splits", include_e3=WITH_E3)
""")]
write(C, "05_fig_parametric.ipynb")
