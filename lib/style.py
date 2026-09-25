"""Every visual decision in the paper's figures, in one file.

Nothing outside this module chooses a colour, a size or a font. The figure notebooks ask for
`style.figure(...)`, `style.dot_ci(...)`, `style.save(...)` and never touch matplotlib's defaults,
so the whole look of the paper is tuned here and the notebooks are rerun.

AIM: a plain, conventional look for a single-column ICLR page - serif text, thin recessive rules,
no decorative tinting, plain titles. Structure is borrowed from the figure that worked (one panel
per pool, the headroom as a light band behind the estimate, the estimate as a dot with its
interval) with the ornament taken off.

COLOUR. Okabe-Ito, the palette the repository already uses, with the purple darkened from #CC79A7
to #A85A87 so every hue clears 3:1 against the page. Checked with the palette validator:

    lightness band   PASS    chroma floor   PASS    normal-vision separation   PASS (worst 16.2)
    contrast >= 3:1  PASS    CVD separation WARN    green vs purple, deutan dE 6.1

That last one sits in the 6-8 floor band, which is admissible only with a second encoding, so every
pool also carries its own marker shape and every panel is titled with the pool's name: colour is
never the only thing telling two series apart. Revisit here if we ever put green and purple in the
same panel without markers.

SIZES. ICLR is a single text column about 5.5 inches wide. `WIDTH` is that; `WIDTH_HALF` is for a
figure meant to sit beside another. Heights are given per panel, not per figure, so a three-pool and
a four-pool figure keep the same row height.
"""
from __future__ import annotations

import os

import matplotlib as mpl
import matplotlib.pyplot as plt

# ------------------------------------------------------------------ the parameters to tune
WIDTH = 5.5
WIDTH_HALF = 2.65
ROW = 1.05                      # height of one panel, inches
PAD = 0.9                       # extra height for axis, labels and legend

POOL_COLOR = {
    "classical_11": "#0072B2",          # blue
    "specialists_14": "#D55E00",  # vermillion
    "sota_8": "#A85A87",                 # purple, darkened for contrast
    "mixed_best_18": "#009E73",          # green
}
POOL_MARKER = {"classical_11": "o", "specialists_14": "s",
               "sota_8": "D", "mixed_best_18": "^"}

INK = "#1a1a1a"
MUTED = "#5a5a5a"
GRID = "#d9d9d9"
BAND = "#e8e8e8"                # the headroom band: neutral, never a tint of the series colour
RULE = "#333333"

FONT_SERIF = ["Times New Roman", "Nimbus Roman", "DejaVu Serif", "serif"]
SIZE = 8.0
SIZE_SMALL = 7.0
SIZE_TITLE = 8.5

OUT = "figures"


def apply():
    """Set the rc parameters. Called once at the top of every figure notebook."""
    mpl.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,                  # embed as TrueType, not Type 3: ICLR asks for it
        "ps.fonttype": 42,
        "font.family": "serif",
        "font.serif": FONT_SERIF,
        "mathtext.fontset": "dejavuserif",
        "font.size": SIZE,
        "axes.titlesize": SIZE_TITLE,
        "axes.labelsize": SIZE,
        "xtick.labelsize": SIZE_SMALL,
        "ytick.labelsize": SIZE_SMALL,
        "legend.fontsize": SIZE_SMALL,
        "axes.edgecolor": RULE,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.linewidth": 1.2,
        "lines.markersize": 4.0,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "legend.frameon": True,
        "legend.framealpha": 1.0,
        "legend.edgecolor": GRID,
        "legend.fancybox": False,
        "legend.borderpad": 0.4,
        "legend.handlelength": 1.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def figure(n_rows=1, width=WIDTH, row=ROW, pad=PAD, **kw):
    """A figure whose height follows the number of panels, so rows keep one size across figures."""
    fig, axes = plt.subplots(n_rows, 1, figsize=(width, n_rows * row + pad), **kw)
    return fig, ([axes] if n_rows == 1 else list(axes))


def grid_x(ax, zero=True):
    """Recessive vertical rules, and a plain line at zero where zero means something."""
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, linestyle="-", linewidth=0.5, color=GRID)
    ax.yaxis.grid(False)
    if zero:
        ax.axvline(0.0, color=RULE, linewidth=0.7, zorder=2)


def grid_y(ax, zero=True):
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, linestyle="-", linewidth=0.5, color=GRID)
    ax.xaxis.grid(False)
    if zero:
        ax.axhline(0.0, color=RULE, linewidth=0.7, zorder=2)


def title(ax, text, right=None):
    """A plain left-aligned panel title, and an optional right-aligned note on the same line."""
    ax.set_title(text, loc="left", color=INK, pad=3)
    if right:
        ax.set_title(right, loc="right", color=MUTED, fontsize=SIZE_SMALL, pad=3)


def dot_ci(ax, y, value, lo, hi, color=INK, marker="o", label=None, size=4.0, lw=1.2, zorder=4):
    """One estimate with its interval, horizontal: the mark the paper uses everywhere."""
    ax.plot([lo, hi], [y, y], color=color, linewidth=lw, solid_capstyle="butt", zorder=zorder)
    for x in (lo, hi):
        ax.plot([x, x], [y - 0.13, y + 0.13], color=color, linewidth=lw, zorder=zorder)
    ax.plot([value], [y], marker=marker, color=color, markersize=size,
            markeredgecolor="white", markeredgewidth=0.5, zorder=zorder + 1, label=label,
            linestyle="none")


def dot_ci_v(ax, x, value, lo, hi, color=INK, marker="o", label=None, size=4.0, lw=1.2, zorder=4):
    """The same mark, vertical."""
    ax.plot([x, x], [lo, hi], color=color, linewidth=lw, solid_capstyle="butt", zorder=zorder)
    for y in (lo, hi):
        ax.plot([x - 0.13, x + 0.13], [y, y], color=color, linewidth=lw, zorder=zorder)
    ax.plot([x], [value], marker=marker, color=color, markersize=size,
            markeredgecolor="white", markeredgewidth=0.5, zorder=zorder + 1, label=label,
            linestyle="none")


def bar_ci(ax, x, value, lo=None, hi=None, color=INK, width=0.72, label=None, zorder=3,
           edge="white", lw=0.5):
    """A vertical bar from the baseline with its interval on top: the paper's histogram mark.

    The interval is drawn in ink rather than in the bar's colour, so the estimate and its
    uncertainty are not the same visual object.
    """
    ax.bar([x], [value], width=width, color=color, edgecolor=edge, linewidth=lw,
           zorder=zorder, label=label)
    if lo is not None and hi is not None:
        ax.plot([x, x], [lo, hi], color=INK, linewidth=0.9, zorder=zorder + 2,
                solid_capstyle="butt")
        for y in (lo, hi):
            ax.plot([x - width * 0.18, x + width * 0.18], [y, y], color=INK, linewidth=0.9,
                    zorder=zorder + 2)


def bar_ci_h(ax, y, value, lo=None, hi=None, color=INK, height=0.68, label=None, zorder=3,
             edge="white", lw=0.5):
    """A horizontal gain bar with its confidence interval.

    Used when method names, rather than values, are the dense categorical dimension.  Keeping the
    interval in ink makes the uncertainty legible over both positive and negative bars.
    """
    ax.barh([y], [value], height=height, color=color, edgecolor=edge, linewidth=lw,
            zorder=zorder, label=label)
    if lo is not None and hi is not None:
        ax.plot([lo, hi], [y, y], color=INK, linewidth=0.9, zorder=zorder + 2,
                solid_capstyle="butt")
        for x in (lo, hi):
            ax.plot([x, x], [y - height * 0.18, y + height * 0.18], color=INK, linewidth=0.9,
                    zorder=zorder + 2)


def band(ax, y, x0, x1, height=0.62, color=BAND, zorder=1):
    """The headroom behind an estimate: neutral grey, so it reads as a limit and not as a series."""
    ax.barh([y], [x1 - x0], left=x0, height=height, color=color, edgecolor="none", zorder=zorder)


def pool_style(pool):
    return dict(color=POOL_COLOR.get(pool, INK), marker=POOL_MARKER.get(pool, "o"))


def legend(ax_or_fig, handles=None, labels=None, ncol=2, loc="lower center", **kw):
    """One legend, below the figure, in a plain frame."""
    kw.setdefault("bbox_to_anchor", (0.5, -0.02))
    if isinstance(ax_or_fig, plt.Figure):
        return ax_or_fig.legend(handles, labels, ncol=ncol, loc=loc, **kw)
    return ax_or_fig.legend(handles, labels, ncol=ncol, loc=loc, **kw)


def save(fig, name, out=OUT, close=True):
    """Write the vector figure the paper uses and a raster copy to look at."""
    os.makedirs(out, exist_ok=True)
    os.makedirs(os.path.join(out, "png"), exist_ok=True)
    fig.savefig(os.path.join(out, f"{name}.pdf"))
    fig.savefig(os.path.join(out, "png", f"{name}.png"))
    if close:
        plt.close(fig)
    print(f"wrote {out}/{name}.pdf")
    return os.path.join(out, f"{name}.pdf")
