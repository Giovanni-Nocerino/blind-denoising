import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nbwrite import write, HEAD

# ------------------------------------------------------------------ 01 sensitivity
write([("markdown", r"""
# Figure 1 — physical sensitivity of the descriptor

Each column sweeps one physical parameter of one corruption family across its whole range with the
others held at their nominal values; each row is one Z13 coordinate. The cell is the displacement of
that coordinate across the sweep, divided by its noise-floor standard deviation for the same family,
so a value above one means the parameter moves the coordinate further than ordinary variation across
photographs and noise realisations does.

The deployment representation is plotted — `log(marg_var)` and `asinh(marg_kurt)` applied — because
that is the vector the router sees.

Reads `csv/sensitivity_deploy.csv` and `csv/sensitivity_raw.csv`.
"""), ("code", HEAD), ("code", r"""
from matplotlib.colors import LogNorm
from matplotlib.ticker import FixedLocator

def heatmap(which, name):
    S = csv("sensitivity_" + which).set_index("coordinate")
    M = S.values.astype(float)
    fig, ax = plt.subplots(figsize=(style.WIDTH, 3.6))
    im = ax.imshow(np.clip(M, 0.1, 300), aspect="auto", cmap="Blues",
                   norm=LogNorm(vmin=0.1, vmax=300))
    ax.set_xticks(range(M.shape[1]))
    ax.set_xticklabels(list(S.columns), fontsize=style.SIZE_SMALL - 0.5, rotation=90,
                       ha="center", va="top")
    ax.set_yticks(range(M.shape[0])); ax.set_yticklabels(S.index, fontsize=style.SIZE_SMALL)
    ax.set_xticks(np.arange(-0.5, M.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, M.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.7)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, pad=0.015, fraction=0.028)
    cb.locator = FixedLocator([0.1, 1, 10, 100]); cb.update_ticks()
    cb.ax.set_yticklabels(["0.1", "1", "10", "100"], fontsize=style.SIZE_SMALL)
    cb.set_label("displacement / noise-floor s.d.", fontsize=style.SIZE_SMALL)
    cb.outline.set_visible(False)
    style.save(fig, name)

heatmap("deploy", "fig1_sensitivity")
"""), ("code", r"""
C = csv("sensitivity_coverage")
print(C.to_string(index=False, float_format=lambda x: f"{x:7.3f}"))
""")], "01_fig_sensitivity.ipynb")

# ------------------------------------------------------------------ 02 geometry
write([("markdown", r"""
# Figure 2 — the descriptor space

**(a)** the one comparison that tests the claim: decision-class retrieval against the permutation
baseline.  The baseline randomly reassigns conditions to denoisers at fixed group sizes and
rescores the same retrievals; it preserves the pool's decision-class imbalance, so it is the
honest chance line. Exact-condition retrieval is 0.600 for every pool and is stated in the caption;
the majority baseline is retained in `decision_geometry.csv`, not plotted.

**(b)** descriptor distance between two conditions against the dB cost of serving the first with the
second's denoiser, over all 1560 ordered pairs.

Reads `csv/decision_geometry.csv` and `csv/geometry_substitution*.csv`.
"""), ("code", HEAD), ("code", r"""
G = csv("decision_geometry")
pools = [p for p in POOLS if p in set(G.pool)]
#: display names. The paper writes "Specialist" singular, "Pretrained" for sota_8, and calls the descriptor D13; the CSVs
#: still carry the internal keys, so the rename lives here and never in a selection.
PANEL = dict(LABEL, specialists_14="Specialist", sota_8="Pretrained")
PR = csv("geometry_substitution_pairs")
SU = csv("geometry_substitution").set_index("pool")

fig = plt.figure(figsize=(style.WIDTH, 4.25))
grid = fig.add_gridspec(2, len(pools), height_ratios=[1.28, 1.0], hspace=0.40, wspace=0.34)
ax = fig.add_subplot(grid[0, :])
w = 0.31
for i, pool in enumerate(pools):
    decision = G[(G.pool == pool) & (G.quantity == "B decision class")].iloc[0]
    permuted = G[(G.pool == pool) & (G.quantity == "permuted baseline")].iloc[0]
    style.bar_ci(ax, i - w / 2, permuted.value, permuted.lo, permuted.hi,
                 color=style.GRID, width=w * 0.9,
                 label="permuted baseline" if i == 0 else None)
    style.bar_ci(ax, i + w / 2, decision.value, decision.lo, decision.hi,
                 color=style.POOL_COLOR[pool], width=w * 0.9,
                 label="D13 decision-class retrieval" if i == 0 else None)
# No exact-condition rule here: that is a different task with a different chance level (1/40),
# and drawn on this axis it invites a comparison against the permuted decision baseline that means
# nothing. The number lives in the text.
style.grid_y(ax, zero=False)
ax.set_xticks(range(len(pools))); ax.set_xticklabels([PANEL[p] for p in pools])
ax.set_ylim(0, 1.0); ax.set_xlim(-0.55, len(pools) - 0.45)
ax.set_ylabel("share of images")
ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.02), fontsize=style.SIZE_SMALL)

axes = [fig.add_subplot(grid[1, i]) for i in range(len(pools))]
# One vertical scale across the four panels. The ranges differ by less than a factor of 1.5, and a
# shared axis lets the reader compare how expensive confusions are between pools, which is the
# comparison the panel is for.
ymax = PR.substitution_db.max() * 1.06
for ax, pool in zip(axes, pools):
    d = PR[PR.pool == pool]
    z = d[d.shares_candidate]; nz = d[~d.shares_candidate]
    st = style.pool_style(pool)
    ax.scatter(z.distance, z.substitution_db, s=2.0, color=style.GRID, linewidths=0, zorder=2)
    ax.scatter(nz.distance, nz.substitution_db, s=2.6, color=st["color"], alpha=0.55,
               linewidths=0, zorder=3)
    style.grid_y(ax, zero=False)
    r = SU.loc[pool]
    style.title(ax, PANEL[pool])
    ax.text(0.98, 0.95, f"$\\rho$ = {r.rho_nonzero:.2f}", transform=ax.transAxes,
            ha="right", va="top", fontsize=style.SIZE_SMALL, color=style.INK)
    ax.text(0.98, 0.80, f"{r.rho_all_pairs:.2f} all pairs", transform=ax.transAxes,
            ha="right", va="top", fontsize=style.SIZE_SMALL - 1.0, color=style.MUTED)
    ax.set_ylim(-0.4, ymax)
    ax.tick_params(labelsize=style.SIZE_SMALL - 0.5)
for ax in axes[1:]:
    ax.tick_params(axis="y", labelleft=False)
axes[0].set_ylabel("substitution cost (dB)")
fig.supxlabel("descriptor distance between the two conditions", fontsize=style.SIZE, y=0.025)
fig.text(0.01, 0.965, "(a)", fontsize=style.SIZE_SMALL, color=style.MUTED, va="top")
fig.text(0.01, 0.495, "(b)", fontsize=style.SIZE_SMALL, color=style.MUTED, va="top")
fig.subplots_adjust(left=0.13, right=0.99, bottom=0.10, top=0.97)
style.save(fig, "fig2_geometry")
""")], "02_fig_geometry.ipynb")

# ------------------------------------------------------------------ 06 liu + scaling

# ------------------------------------------------------------------ 07 sidd
write([("markdown", r"""
# Figure 7 — real sensor noise

**(a)** what leaving the calibrated envelope costs: routing on 1280 SIDD sRGB validation blocks
against the denoiser a deployment would have fixed on the synthetic calibration set, for the full
descriptor and for the two-coordinate level-only heuristic a practitioner would otherwise use.

**(b)** what repairs it: the same routing as real references enter the library. This panel is about
the Z13 arm, which is the arm the question is about.

Reads `csv/sidd_cost.csv` and `csv/sidd_covering_paper.csv`.
"""), ("code", HEAD), ("code", r"""
K = csv("sidd_cost")
K = K[(K.metric == "gain vs synthetic fixed") & (K.arm == "Z13")]
#: match on the pool KEY, never on the display string: the axis label is renamed freely below and
#: a rename must not silently empty a selection.
PANEL = dict(LABEL, specialists_14="Specialist", sota_8="Pretrained")
PL = [p for p in POOLS if LABEL[p] in set(K.pool_label)]
if len(PL) != len(POOLS):
    print("WARNING csv/sidd_cost.csv is missing "
          f"{[LABEL[p] for p in POOLS if p not in PL]} - rerun 00b with a fresh kernel")

"""), ("code", r"""
V = csv("sidd_covering_paper")
LIB = ["synthetic", "synthetic + SIDD Small", "SIDD Small only"]
SHADE = [1.0, 0.62, 0.32]
fig, ax = plt.subplots(figsize=(style.WIDTH_HALF * 1.9, 2.1))
w = 0.26
for i, p in enumerate(PL):
    d = V[V.pool_label == LABEL[p]].set_index("library")
    base = style.POOL_COLOR[p]
    for j, lib in enumerate(LIB):
        r = d.loc[lib]
        col = mpl_blend(base, SHADE[j])
        style.bar_ci(ax, i + (j - 1) * w, r.gain, r.gain_lo, r.gain_hi, color=col, width=w * 0.9)
style.grid_y(ax)
ax.set_xticks(range(len(PL))); ax.set_xticklabels([PANEL[p] for p in PL])
ax.set_xlim(-0.6, len(PL) - 0.4)
ax.set_ylabel("gain over the synthetic\ncalibration-fixed denoiser (dB)")
#: One legend key per library, drawn as one swatch per pool at that library's shade. The hue
#: already encodes the pool on the x axis, so a single-hue key would describe only half of what
#: the bars carry; a multicolour swatch says "this shade, in every pool" and nothing more.
from matplotlib.legend_handler import HandlerTuple
handles = [tuple(Patch(facecolor=mpl_blend(style.POOL_COLOR[p], SHADE[j]), edgecolor="none")
                 for p in PL) for j in range(len(LIB))]
ax.legend(handles, LIB, ncol=1, loc="upper left", fontsize=style.SIZE_SMALL,
          handlelength=2.6, handletextpad=0.6,
          handler_map={tuple: HandlerTuple(ndivide=None, pad=0.0)})
style.save(fig, "fig7b_sidd_covering")
""")], "07_fig_sidd.ipynb")
