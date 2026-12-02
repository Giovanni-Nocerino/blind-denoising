#!/usr/bin/env python3
"""Slide-sized PCA figures for the TIP story deck (2 Dec 2026).

    python slides_figs.py   -> results/figures/slides/*.png

Same PCA as pca_dscon.py (fitted on the standardized bank of single noises; JPEG and SIDD projected),
but one panel per figure, large type, background matching the deck.
  before_after.png   dscon (PC1-PC2) vs dscon+gamma (PC1-PC3): additive and signal-dependent highlighted
  families.png       dscon+gamma PC1-PC3, every family group, JPEG and SIDD, with the loadings
  denoisers.png      dscon+gamma PC1-PC3, coloured by the group of the oracle denoiser
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cover_ood as CO                                                 # noqa: E402
import mixture_design as MD                                            # noqa: E402

OUT = HERE / "results" / "figures" / "slides"; OUT.mkdir(parents=True, exist_ok=True)
BG, INK, MUTED, GREY = "#F7F6F2", "#1F2430", "#5B6170", "#D9D7D0"
CAT = {"additive": "#0072B2", "signal-dependent": "#E69F00", "impulse": "#D55E00", "structured": "#56B4E9",
       "JPEG q20/10/5": "#009E73", "SIDD (real)": "#CC79A7"}
DSC = ["corr_amount", "corr_scale", "corr_orient", "fine_hv", "marg_var", "imp_frac", "clip_frac"]
FAM = {"gaussian": "additive", "laplacian": "additive", "uniform": "additive", "poisson": "signal-dependent",
       "speckle": "signal-dependent", "impulse": "impulse"}
plt.rcParams.update({"font.size": 17, "axes.edgecolor": "#B9B6AD", "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "text.color": INK, "figure.facecolor": BG, "axes.facecolor": BG,
                     "savefig.facecolor": BG})


def load():
    S = CO.add_jstrong(CO.add_fbcnn(CO.assemble()))
    S = CO.add_extra(S, ["gamma"])
    names = np.array(MD.UNION36 + ["FBCNN"])
    rows = []
    for s in ("singles", "JPEG q20/10/5", "SIDD val"):
        d = S[s]
        fam = (np.array([FAM.get(c.rsplit("_", 2)[0], "structured") for c in d["cond"]]) if s == "singles"
               else np.array([{"JPEG q20/10/5": "JPEG q20/10/5", "SIDD val": "SIDD (real)"}[s]] * len(d["cond"])))
        X = np.asarray(d["DS_gamma"], float)
        rows.append(pd.DataFrame(X, columns=DSC + ["gamma"]).assign(set=s, group=fam,
                                                                    best=names[np.asarray(d["P"]).argmax(1)]))
    return pd.concat(rows, ignore_index=True)


def pca(df, cols):
    X = df[cols].to_numpy(float); bank = (df.set == "singles").to_numpy()
    mu, sd = X[bank].mean(0), X[bank].std(0); sd = np.where(sd < 1e-12, 1, sd)
    Z = (X - mu) / sd
    ev, V = np.linalg.eigh(np.cov(Z[bank].T)); o = ev.argsort()[::-1]; ev, V = ev[o], V[:, o]
    V *= np.sign(V[np.abs(V).argmax(0), range(V.shape[1])])
    return Z @ V, V, ev / ev.sum()


def lims(a):
    lo, hi = np.percentile(a, [0.3, 99.7]); p = 0.05 * (hi - lo); return lo - p, hi + p


def scatter(ax, Y, a, b, df, order, colors, expl, V=None, cols=None, size=3):
    x, y = Y[:, a], Y[:, b]
    ax.scatter(x, y, s=2, c=GREY, lw=0, rasterized=True)
    for k, c in zip(order, colors):
        m = (df["key"] == k).to_numpy()
        ax.scatter(x[m], y[m], s=size, c=c, lw=0, alpha=.55, rasterized=True)
    ax.set_xlim(lims(x)); ax.set_ylim(lims(y))
    ax.set_xlabel(f"PC{a + 1} ({100 * expl[a]:.0f}% of bank variance)"); ax.set_ylabel(f"PC{b + 1} ({100 * expl[b]:.0f}%)")
    ax.tick_params(labelsize=14)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    if V is not None:
        xl, yl = ax.get_xlim(), ax.get_ylim(); sc = 0.78 * min(xl[1], -xl[0], yl[1], -yl[0])
        for j, n in enumerate(cols):
            v = V[j, [a, b]] * sc / np.abs(V[:, [a, b]]).max()
            if np.hypot(*v) < 0.25 * sc: continue
            ax.annotate("", xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6))
            ax.text(*(v * 1.12), n, fontsize=16, ha="center", va="center", color=INK,
                    fontweight="bold" if n == "gamma" else "normal",
                    bbox=dict(boxstyle="round,pad=0.15", fc=BG, ec="none", alpha=.8))


def legend(fig, order, colors, ncol, y=0.0):
    hs = [plt.Line2D([], [], marker="o", ls="", ms=12, color=c) for c in colors]
    fig.legend(hs, order, loc="lower center", ncol=ncol, frameon=False, fontsize=17, bbox_to_anchor=(0.5, y))


def main():
    df = load()
    print({s: len(g) for s, g in df.groupby("set")})
    Y7, _, e7 = pca(df, DSC)
    Y8, V8, e8 = pca(df, DSC + ["gamma"])
    print("explained dscon+gamma:", np.round(e8, 3))

    # before / after: only singles, additive vs signal-dependent highlighted
    df["key"] = df.group
    sing = (df.set == "singles").to_numpy()
    fig, axs = plt.subplots(1, 2, figsize=(16, 6.6))
    for ax, (Y, a, b, e, t) in zip(axs, ((Y7, 0, 1, e7, "dscon (7 coordinates)"), (Y8, 0, 2, e8, "dscon + γ (8 coordinates)"))):
        scatter(ax, Y[sing], a, b, df[sing].reset_index(drop=True), ["additive", "signal-dependent"],
                [CAT["additive"], CAT["signal-dependent"]], e, size=4)
        ax.set_title(t, fontsize=20, loc="left", pad=12)
    legend(fig, ["additive (Gaussian, Laplacian, uniform)", "signal-dependent (Poisson, speckle)", "other single noises"],
           [CAT["additive"], CAT["signal-dependent"], GREY], 3)
    fig.tight_layout(rect=(0, 0.09, 1, 1)); fig.savefig(OUT / "before_after.png", dpi=150); plt.close(fig)

    # families, with loadings
    order = ["additive", "signal-dependent", "impulse", "structured", "JPEG q20/10/5", "SIDD (real)"]
    fig, ax = plt.subplots(figsize=(16, 8.2))
    scatter(ax, Y8, 0, 2, df, order, [CAT[k] for k in order], e8, V8, DSC + ["gamma"], size=4)
    legend(fig, ["additive", "signal-dependent", "impulse", "structured (correlated, banding, anisotropic, annular)",
                 "JPEG q20/10/5", "SIDD (real)"], [CAT[k] for k in order], 3)
    fig.tight_layout(rect=(0, 0.13, 1, 1)); fig.savefig(OUT / "families.png", dpi=150); plt.close(fig)

    # oracle denoiser groups
    import pca_dscon as PD
    df["key"] = [PD.denoiser_group(n) for n in df.best]
    dg = ["classical filters", "our specialists (M_)", "pretrained, Gaussian", "pretrained, real noise", "FBCNN (JPEG)"]
    dc = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#222222"]
    fig, ax = plt.subplots(figsize=(16, 8.2))
    scatter(ax, Y8, 0, 2, df, dg, dc, e8, V8, DSC + ["gamma"], size=4)
    legend(fig, [f"{k} ({(df.key == k).sum():,})" for k in dg], dc, 3)
    fig.tight_layout(rect=(0, 0.13, 1, 1)); fig.savefig(OUT / "denoisers.png", dpi=150); plt.close(fig)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
