#!/usr/bin/env python3
"""PCA of the dscon space (7 coordinates) over the TIP-scope cells. Post-freeze.

    python pca_dscon.py

Cells: singles (bank, 18,000), mixtures (13,500), JPEG q20/10/5 (900), SIDD val (1,280). Standardised
as the router does (mean and sd of the parametric bank, fold ALL); PCA fitted on the bank and every
other set projected onto it. Best denoiser = oracle over the pool of 37 (Union-36 + FBCNN).
The family figure leaves the mixtures out and is drawn for PC1-PC2, PC1-PC3 and PC2-PC3.
Writes results/figures/pca_dscon_family{,_pc13,_pc23}.png, pca_dscon_denoiser.png and results/pca_dscon.csv (loadings).
"""
from __future__ import annotations
import os, sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cover_ood as CO                                                   # noqa: E402

OUT = HERE / "results" / "figures"; OUT.mkdir(parents=True, exist_ok=True)
SETS = ["singles", "mixtures", "JPEG q20/10/5", "SIDD val"]
NAMES = ["corr_amount", "corr_scale", "corr_orient", "fine_hv", "marg_var", "imp_frac", "clip_frac"]
# EXTRA=sig_slope|nlf_lin|nlf_quad|nlf: dscon plus a signal-dependence coordinate (cover_ood.add_extra)
EXTRA = os.environ.get("EXTRA", "")
if EXTRA:
    NAMES = NAMES + (["nlf_lin", "nlf_quad"] if EXTRA == "nlf" else [EXTRA])
SFX = f"_{EXTRA}" if EXTRA else ""
GREY = "#d4d4d4"
CAT = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9", "#000000"]


def denoiser_group(n):
    if n == "FBCNN":
        return "FBCNN (JPEG)"
    if n in ("S_SCUNet_real", "S_Restormer_real", "S_NAFNet_SIDD_w32"):
        return "pretrained, real noise"
    if n.startswith("S_"):
        return "pretrained, Gaussian"
    if n.startswith("M_"):
        return "our specialists (M_)"
    return "classical filters"


def load():
    S = CO.add_jstrong(CO.add_fbcnn(CO.assemble()))
    key = "DS"
    if EXTRA:
        S = CO.add_extra(S, [EXTRA]); key = f"DS_{EXTRA}"
    names = [*__import__("mixture_design").UNION36, "FBCNN"]
    rows = []
    for s in SETS:
        d = S[s]; best = np.asarray(d["P"]).argmax(1)
        fam = (np.array([c.rsplit("_", 1)[0] for c in d["cond"]]) if s == "singles"
               else np.array([{"mixtures": "mixtures", "JPEG q20/10/5": "JPEG q20/10/5", "SIDD val": "SIDD (real)"}[s]] * len(best)))
        rows.append(pd.DataFrame(dict(set=s, family=fam, cond=d["cond"], best=np.array(names)[best])).assign(
            **{n: d[key][:, j] for j, n in enumerate(NAMES)}))
    return pd.concat(rows, ignore_index=True)


def main():
    df = load()
    X = df[NAMES].to_numpy(float)
    bank = (df.set == "singles").to_numpy()
    mu, sd = X[bank].mean(0), X[bank].std(0); sd = np.where(sd < 1e-12, 1, sd)
    Z = (X - mu) / sd
    C = np.cov(Z[bank].T); ev, V = np.linalg.eigh(C); o = ev.argsort()[::-1]; ev, V = ev[o], V[:, o]
    V *= np.sign(V[np.abs(V).argmax(0), range(V.shape[1])])               # deterministic signs
    Y = Z @ V
    for k in range(3): df[f"PC{k + 1}"] = Y[:, k]
    expl = ev / ev.sum()
    pd.DataFrame(V, index=NAMES, columns=[f"PC{i + 1}" for i in range(len(NAMES))]).assign().T.assign(
        explained=expl).to_csv(HERE / "results" / f"pca_dscon{SFX}.csv")
    print("explained variance (bank):", np.round(expl, 3))
    print(pd.DataFrame(V[:, :3], index=NAMES, columns=["PC1", "PC2", "PC3"]).round(2))
    pad = lambda a: (a[0] - 0.05 * (a[1] - a[0]), a[1] + 0.05 * (a[1] - a[0]))
    cur = {}

    def set_pair(a, b):
        """Plot principal components a and b (0-based) from here on."""
        cur.update(a=a, b=b, x=f"PC{a + 1}", y=f"PC{b + 1}",
                   xl=pad(np.percentile(df[f"PC{a + 1}"], [0.2, 99.8])), yl=pad(np.percentile(df[f"PC{b + 1}"], [0.2, 99.8])),
                   lab=(f"PC{a + 1} ({100 * expl[a]:.0f}% of bank variance)", f"PC{b + 1} ({100 * expl[b]:.0f}%)"))
    set_pair(0, 1)

    def frame(ax, title=None):
        ax.set_xlim(cur["xl"]); ax.set_ylim(cur["yl"]); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_color("#bbbbbb")
        if title: ax.set_title(title, fontsize=9)

    def overview(ax, col, order, colors, label_counts=True, df=df):
        x, y, xl, yl = df[cur["x"]], df[cur["y"]], cur["xl"], cur["yl"]
        ax.scatter(x, y, s=1, c=GREY, lw=0, rasterized=True)
        for k, c in zip(order, colors):
            m = df[col] == k
            ax.scatter(x[m], y[m], s=2 if m.sum() > 2000 else 4, c=c, lw=0, alpha=.5, rasterized=True,
                       label=f"{k} ({m.sum():,})" if label_counts else k)
        frame(ax); ax.set_xlabel(cur["lab"][0], fontsize=9); ax.set_ylabel(cur["lab"][1], fontsize=9)
        ax.set_xticks(np.arange(np.ceil(xl[0]), xl[1], 2)); ax.set_yticks(np.arange(np.ceil(yl[0]), yl[1], 2))
        ax.tick_params(labelsize=7, colors="#666666")
        leg = ax.legend(fontsize=8, markerscale=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
        for h in leg.legend_handles: h.set_alpha(1)
        sc = 0.8 * min(xl[1], -xl[0], yl[1], -yl[0])                    # every arrow and label stays inside the axes
        for j, n in enumerate(NAMES):
            ab = [cur["a"], cur["b"]]; v = V[j, ab] * sc / np.abs(V[:, ab]).max()
            if np.hypot(*v) < 0.25 * sc: continue
            ax.annotate("", xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1))
            ax.text(*(v * 1.08), n, fontsize=7.5, color="#333333", ha="center", va="center", clip_on=True)

    def grid(fig, gs, col, keys, color="#0072B2", df=df, ncol=4):
        for i, k in enumerate(keys):
            ax = fig.add_subplot(gs[i // ncol, i % ncol])
            x, y = df[cur["x"]], df[cur["y"]]
            ax.scatter(x, y, s=1, c=GREY, lw=0, rasterized=True)
            m = df[col] == k
            ax.scatter(x[m], y[m], s=2 if m.sum() > 1500 else 4, c=color, lw=0, alpha=.6, rasterized=True)
            frame(ax, f"{k}  (n={m.sum():,})")

    # by corruption family ------------------------------------------------------------------------
    # families as the published tables group them (lib/loaders.py family_of); in the overview the four
    # spatially structured families share one colour
    FAM = {"gaussian": "additive", "laplacian": "additive", "uniform": "additive", "poisson": "signal-dependent",
           "speckle": "signal-dependent", "impulse": "impulse"}
    df["fam"] = [FAM.get(f, f) for f in df.family]
    STRUCT = ("correlated", "banding", "anisotropic", "annular")
    df["macro"] = ["structured (corr., banding, aniso., annular)" if f in STRUCT else f for f in df.fam]
    fams = ["additive", "signal-dependent", "impulse", *STRUCT, "JPEG q20/10/5", "SIDD (real)"]
    macro = ["additive", "signal-dependent", "impulse", "structured (corr., banding, aniso., annular)",
             "JPEG q20/10/5", "SIDD (real)"]
    df["qset"] = df.set.map({"singles": "single noises (bank)", "mixtures": "mixtures", "JPEG q20/10/5": "JPEG q20/10/5",
                             "SIDD val": "SIDD (real)"})
    nomix = df[df.set != "mixtures"]                                     # mixtures left out of this figure
    for (a, b), suffix in (((0, 1), ""), ((0, 2), "_pc13"), ((1, 2), "_pc23")):
        set_pair(a, b)
        fig = plt.figure(figsize=(14, 11.5), constrained_layout=True)
        sf = fig.subfigures(2, 1, height_ratios=[1.1, 1.2])
        ax = sf[0].add_subplot(1, 2, 1)
        overview(ax, "macro", macro, [CAT[0], CAT[1], CAT[4], CAT[5], CAT[2], CAT[3]], df=nomix)
        ax.set_title(f"{'dscon+' + EXTRA if EXTRA else 'dscon'} space, {cur['x']} vs {cur['y']}: noise families, with the loadings of the {len(NAMES)} coordinates", fontsize=10)
        ax2 = sf[0].add_subplot(1, 2, 2)
        ax2.bar(range(1, len(NAMES) + 1), 100 * expl, color="#0072B2", width=.6)
        ax2.plot(range(1, len(NAMES) + 1), 100 * np.cumsum(expl), color="#333333", lw=2, marker="o", ms=4)
        ax2.set_xlabel("principal component", fontsize=9); ax2.set_ylabel("% of bank variance (bars), cumulative (line)", fontsize=9)
        ax2.set_ylim(0, 102); ax2.tick_params(labelsize=8); ax2.grid(axis="y", color="#eeeeee"); ax2.set_axisbelow(True)
        for s in ("top", "right"): ax2.spines[s].set_visible(False)
        ax2.set_title("explained variance", fontsize=10)
        gs = sf[1].add_gridspec(3, 3)
        grid(sf[1], gs, "fam", fams, df=nomix, ncol=3)
        sf[1].suptitle("one panel per noise family, as the paper's tables group them (mixtures not shown; all other cells in grey behind)", fontsize=10)
        fig.savefig(OUT / f"pca_dscon{SFX}_family{suffix}.png", dpi=170); plt.close(fig)
    set_pair(0, 1)

    # by best denoiser ------------------------------------------------------------------------------
    df["group"] = df.best.map(denoiser_group)
    groups = ["classical filters", "our specialists (M_)", "pretrained, Gaussian", "pretrained, real noise", "FBCNN (JPEG)"]
    def denoiser_figure(data, path, qsets, note):
        top = data.best.value_counts().index[:15].tolist()
        data = data.assign(best15=np.where(data.best.isin(top), data.best, "other"))
        fig = plt.figure(figsize=(14, 13), constrained_layout=True)
        sf = fig.subfigures(2, 1, height_ratios=[1.1, 1.6])
        ax = sf[0].add_subplot(1, 2, 1)
        overview(ax, "group", groups, CAT[:5], df=data)
        ax.set_title(f"best denoiser (oracle, pool of 37), grouped; {cur['x']} vs {cur['y']}", fontsize=10)
        ax2 = sf[0].add_subplot(1, 2, 2)
        tab = pd.crosstab(data.qset, data.group, normalize="index").reindex(columns=groups, fill_value=0).loc[qsets] * 100
        left = np.zeros(len(tab))
        for g, c in zip(groups, CAT):
            ax2.barh(range(len(tab)), tab[g], left=left, color=c, height=.6, edgecolor="white", lw=1.5, label=g)
            for i, (l, w) in enumerate(zip(left, tab[g])):
                if w >= 7: ax2.text(l + w / 2, i, f"{w:.0f}%", ha="center", va="center", fontsize=7.5, color="white")
            left += tab[g].to_numpy()
        ax2.set_yticks(range(len(tab))); ax2.set_yticklabels(tab.index, fontsize=8.5); ax2.invert_yaxis()
        ax2.set_xlim(0, 100); ax2.set_xlabel("% of cells whose oracle is in the group", fontsize=9); ax2.tick_params(labelsize=8)
        for s_ in ("top", "right"): ax2.spines[s_].set_visible(False)
        ax2.set_title("oracle share by query set", fontsize=10)
        gs = sf[1].add_gridspec(4, 4)
        grid(sf[1], gs, "best15", top + ["other"], color="#D55E00", df=data)
        sf[1].suptitle(f"one panel per oracle denoiser (the 15 most frequent; {note})", fontsize=10)
        fig.savefig(path, dpi=170); plt.close(fig)

    allq = ["single noises (bank)", "mixtures", "JPEG q20/10/5", "SIDD (real)"]
    denoiser_figure(df, OUT / f"pca_dscon{SFX}_denoiser.png", allq, "all cells in grey behind")
    # the same cells as the family figure (no mixtures), on the three planes
    for (a, b), suffix in (((0, 1), ""), ((0, 2), "_pc13"), ((1, 2), "_pc23")):
        set_pair(a, b)
        denoiser_figure(df[df.set != "mixtures"], OUT / f"pca_dscon{SFX}_denoiser_nomix{suffix}.png", [q for q in allq if q != "mixtures"],
                        "mixtures not shown; all other cells in grey behind")
    set_pair(0, 1)
    print("wrote", OUT, f"pca_dscon{SFX}_*.png")


if __name__ == "__main__":
    main()
