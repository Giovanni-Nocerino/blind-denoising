#!/usr/bin/env python3
"""Journal figures 2-4: the descriptor space, routing against output selectors, and the gains on the
parametric splits and the mixtures. Pool of 36 (Union-36), dscon + gamma. 2 Dec 2026.

    TIP=1 python fig_tip.py          # after param_knn.py and TIP=1 EXTRA=gamma KNN=5 cover_ood.py run

Writes results/figures/paper/fig{2,3,4}_tip.{pdf,png} and the numbers behind them as
results/fig{2,3,4}_tip*.csv. The look comes from submission/lib/style.py (the conference figures).

Fig. 2  (a) with the 5 nearest neighbours (other nine domains, all 105 conditions: 60 single-noise
        conditions and 45 mixtures), as the router: share of images whose neighbours' plurality
        condition is the query's, whose routed candidate is the best candidate of the query's
        condition, and the permuted baseline (agreement(); fig2_knn.py compares k = 1 and 5). Best
        candidate of a condition: highest mean PSNR over the 36 candidates on the other nine domains. (b) PCA of dscon + gamma fitted on the
        standardised single-noise cells, PC1 against PC3 (PC3 is mostly gamma), mixtures in grey.
        (c) substitution loss against the standardised distance between condition centroids, for
        every ordered pair whose best candidates differ (lib/geometry.substitution).
Fig. 3  mixtures (13,500 cells), routing with dscon + gamma 5-NN (single-noise references only; plus
        the calibration references of the query's own pair; plus those of all 45 pairs) against NIQE, CLIP-IQA+ and
        MC-SURE run on all 36 outputs; all 45 pairs and the three frozen strata.
Fig. 4  (a) parametric S1/S2/S3 (param_knn.csv): dscon + gamma 5-NN.
        (b) mixtures, all 45 pairs, the three routing variants of Fig. 3. (c) the 45 pairs as a
        10 x 10 matrix of families: above the diagonal with the references of the same pair, below
        with single-noise references only.
"""
from __future__ import annotations
import os, sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
SUB = HERE.parent.parent / "submission"
sys.path[:0] = [str(HERE), str(SUB / "lib")]
os.environ.setdefault("TIP", "1")
import cover_ood as CO                                               # noqa: E402
import mixture_design as MD                                          # noqa: E402
import stats as ST                                                   # noqa: E402
import style                                                         # noqa: E402

style.apply()
R = HERE / "results"
OUT = R / "figures" / "paper"
W = 7.16                                                             # IEEE two-column text width (in)

FAMILIES = ["gaussian", "laplacian", "uniform", "poisson", "speckle", "impulse",
            "correlated", "banding", "anisotropic", "annular"]
FNAME = {"correlated": "Correlated"}
COL = {"gaussian": "#1f77b4", "laplacian": "#ff7f0e", "uniform": "#2ca02c", "poisson": "#d62728",
       "speckle": "#9467bd", "impulse": "#8c564b", "correlated": "#e377c2", "banding": "#006d6f",
       "anisotropic": "#bcbd22", "annular": "#17becf"}               # the conference family palette
MIX_COL = "#c2c2c2"
ROUTE = "#0072B2"                                                    # routing, dscon + gamma
ROUTE_U, ROUTE_B = "#D55E00", "#8a8a8a"                              # + all 45 pairs; single-noise refs only
STRATA = {"impulse": lambda a, b: "impulse" in (a, b),
          "banding or anisotropic": lambda a, b: "impulse" not in (a, b) and bool({a, b} & {"banding", "anisotropic"}),
          "other": lambda a, b: "impulse" not in (a, b) and not ({a, b} & {"banding", "anisotropic"})}
FIXED = "S_SCUNet_real"


def fam_of(c):
    return c.split("_v3")[0]


def grid(values, dom, img, cond, conds):
    """(n_dom, n_img, n_cond, n_arm) array for stats.boot from per-cell arms."""
    doms = sorted(set(dom)); di = np.array([doms.index(d) for d in dom])
    ci = {c: j for j, c in enumerate(conds)}; cj = np.array([ci[c] for c in cond])
    V = np.stack(values, -1)
    G = np.full((len(doms), img.max() + 1, len(conds), V.shape[1]), np.nan)
    G[di, img, cj] = V
    assert not np.isnan(G).any()
    return G


def boot_rows(G, arms, **extra):
    pt, dr = ST.boot(G)
    return [dict(arm=a, value=pt[i], lo=ST.ci(dr[:, i])[0], hi=ST.ci(dr[:, i])[1], **extra)
            for i, a in enumerate(arms)]


def load():
    S = CO.add_extra(CO.add_fbcnn(CO.assemble()), ["gamma"])
    sg, mx = S["singles"], S["mixtures"]
    X = np.r_[sg["DS_gamma"], mx["DS_gamma"]].astype(float)
    P = np.r_[sg["P"], mx["P"]][:, :36].astype(float)
    cond = np.r_[sg["cond"], mx["cond"]].astype(str)
    dom = np.r_[sg["dom"], mx["dom"]].astype(str)
    img = np.r_[sg["img"], mx["img"]].astype(int)
    kind = np.r_[np.full(len(sg["cond"]), "single"), np.full(len(mx["cond"]), "mixture")]
    return dict(X=X, P=P, cond=cond, dom=dom, img=img, kind=kind, S=S)


# ------------------------------------------------------------------ Fig. 2
K_AGREE = 5                                                          # neighbours, as the router


def agreement(D, ks=(1, 5), n_perm=200, seed=20260915):
    """Neighbour agreement over the 105 conditions, references from the other nine domains.

    For each k: "same condition" = the plurality condition of the k neighbours is the query's;
    "same best candidate" = the router's choice (mean of the neighbours' condition PSNR vectors,
    argmax) is the best candidate of the query's condition; "permuted baseline" = the same with the
    condition -> PSNR-vector assignment permuted among conditions (each vector keeps its argmax, so
    the number of conditions each candidate wins is unchanged), mean over n_perm permutations.
    For k = 1 it equals the closed form of lib/decision.py in expectation.
    """
    X, P, cond, dom, img, kind = D["X"], D["P"], D["cond"], D["dom"], D["img"], D["kind"]
    conds = sorted(set(cond)); cidx = {c: j for j, c in enumerate(conds)}; cj = np.array([cidx[c] for c in cond])
    nc = len(conds); rng = np.random.default_rng(seed)
    res = {k: dict(exact=np.zeros(len(X)), same=np.zeros(len(X)), perm=np.zeros(len(X))) for k in ks}
    for t in sorted(set(dom)):
        r, q = np.flatnonzero(dom != t), np.flatnonzero(dom == t)
        mu, sd = X[r].mean(0), X[r].std(0); sd = np.where(sd < 1e-12, 1, sd)
        Rz, Qz = (X[r] - mu) / sd, (X[q] - mu) / sd; rr = (Rz ** 2).sum(1)
        D2 = np.concatenate([(Qz[i:i + 512] ** 2).sum(1)[:, None] - 2 * Qz[i:i + 512] @ Rz.T + rr
                             for i in range(0, len(q), 512)])
        L = np.stack([P[r[cj[r] == c]].mean(0) for c in range(nc)]); pref = L.argmax(1)
        own = cj[q]
        for k in ks:
            nk = D2.argmin(1)[:, None] if k == 1 else np.argpartition(D2, k - 1, 1)[:, :k]
            nb = cj[r[nk]]
            counts = np.apply_along_axis(lambda v: np.bincount(v, minlength=nc), 1, nb)
            res[k]["exact"][q] = counts.argmax(1) == own
            res[k]["same"][q] = L[nb].mean(1).argmax(1) == pref[own]
            acc = np.zeros(len(q))
            for _ in range(n_perm):
                Lp = L[rng.permutation(nc)]
                acc += Lp[nb].mean(1).argmax(1) == Lp.argmax(1)[own]
            res[k]["perm"][q] = acc / n_perm
    rows = []
    for name, sel in (("single noises", kind == "single"), ("mixtures", kind == "mixture"), ("all", np.ones(len(X), bool))):
        cs = sorted(set(cond[sel]))
        for k in ks:
            G = grid([res[k][m][sel] for m in ("exact", "same", "perm")], dom[sel], img[sel], cond[sel], cs)
            rows += boot_rows(G, ["same condition", "same best candidate", "permuted baseline"], queries=name, k=k)
    return pd.DataFrame(rows)


def fig2(D):
    X, P, cond, dom, img, kind = D["X"], D["P"], D["cond"], D["dom"], D["img"], D["kind"]
    conds = sorted(set(cond[kind == "single"]), key=lambda c: (FAMILIES.index(fam_of(c)), c)) + \
        sorted(set(cond[kind == "mixture"]))
    cidx = {c: j for j, c in enumerate(conds)}; cj = np.array([cidx[c] for c in cond])
    A = agreement(D, ks=(K_AGREE,))

    # substitution loss: condition means over all domains, centroids standardised over all cells
    M = np.stack([P[cj == c].mean(0) for c in range(len(conds))])
    pref = M.argmax(1); best = M.max(1)
    cost = best[:, None] - M[np.arange(len(conds))[:, None], pref[None, :]]
    s = X.std(0); cen = np.stack([X[cj == c].mean(0) for c in range(len(conds))]) / s
    dist = np.sqrt(((cen[:, None] - cen[None]) ** 2).sum(-1))
    iu = ~np.eye(len(conds), dtype=bool); nz = iu & (cost > 1e-9)
    rho, p = spearmanr(dist[nz], cost[nz])
    i, j = np.where(nz)
    ismix = np.array([c in set(cond[kind == "mixture"]) for c in conds])
    PR = pd.DataFrame(dict(condition=[conds[a] for a in i], served_by=[conds[b] for b in j], distance=dist[i, j],
                           substitution_db=cost[i, j], any_mixture=ismix[i] | ismix[j]))
    SU = dict(rho=rho, p=p, n=int(nz.sum()), n_pairs=int(iu.sum()), zero_share=float(1 - nz.sum() / iu.sum()),
              n_groups=len(set(pref)))

    # PCA on the standardised single-noise cells
    sg = kind == "single"
    mu, sd = X[sg].mean(0), X[sg].std(0); Z = (X - mu) / sd
    ev, V = np.linalg.eigh(np.cov(Z[sg].T)); o = ev.argsort()[::-1]; ev, V = ev[o], V[:, o]
    V *= np.sign(V[np.abs(V).argmax(0), range(V.shape[1])])
    Y = Z @ V; expl = ev / ev.sum()

    A.to_csv(R / "fig2_tip_agreement.csv", index=False)
    PR.to_csv(R / "fig2_tip_substitution_pairs.csv", index=False)
    pd.DataFrame([SU]).to_csv(R / "fig2_tip_substitution.csv", index=False)
    pd.DataFrame(V.T, index=[f"PC{k + 1}" for k in range(V.shape[1])], columns=CO_NAMES).assign(
        explained=expl).to_csv(R / "fig2_tip_pca.csv")

    fig = plt.figure(figsize=(W, 2.45))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.25, 1.0], wspace=0.62)
    # (a)
    ax = fig.add_subplot(gs[0])
    groups = ["single noises", "mixtures", "all"]
    bars = [("same condition", style.MUTED), ("permuted baseline", style.GRID), ("same best candidate", ROUTE)]
    w = 0.26
    for gi, g in enumerate(groups):
        for bi, (arm, col) in enumerate(bars):
            r = A[(A.queries == g) & (A.arm == arm)].iloc[0]
            style.bar_ci(ax, gi + (bi - 1) * w, r.value, r.lo, r.hi, color=col, width=w * 0.92)
            if arm == "same best candidate":
                ax.text(gi + (bi - 1) * w, r.hi + 0.02, f"{100 * r.value:.0f}", ha="center", va="bottom",
                        fontsize=style.SIZE_SMALL - 1, color=style.INK)
    style.grid_y(ax, zero=False)
    ax.set_xticks(range(3)); ax.set_xticklabels(["single\nnoises", "mixtures", "all"], fontsize=style.SIZE_SMALL)
    ax.set_ylim(0, 1.0); ax.set_xlim(-0.55, 2.55); ax.set_ylabel("share of images (5 nearest references)")
    ax.legend([Patch(facecolor=c, edgecolor="none") for _, c in bars],
              ["same condition", "same best denoiser,\nrandom assignment", "same best denoiser"], loc="lower center",
              bbox_to_anchor=(0.5, 1.0), ncol=1, frameon=False, fontsize=style.SIZE_SMALL - 0.5,
              handlelength=1.2, borderpad=0.1, labelspacing=0.25)
    # (b)
    ax = fig.add_subplot(gs[1])
    a, b = 0, 2
    m = kind == "mixture"
    ax.scatter(Y[m, a], Y[m, b], s=0.5, c=MIX_COL, alpha=.4, lw=0, zorder=1, rasterized=True)
    fam = np.array([fam_of(c) if k == "single" else "" for c, k in zip(cond, kind)])
    spread = {f: float(np.linalg.norm(Y[fam == f][:, :3] - Y[fam == f][:, :3].mean(0), axis=1).mean()) for f in FAMILIES}
    for k, f in enumerate(sorted(FAMILIES, key=lambda f: -spread[f])):
        s_ = fam == f
        ax.scatter(Y[s_, a], Y[s_, b], s=0.6, c=[COL[f]], alpha=.6, lw=0, zorder=2 + k, rasterized=True)
    lo = np.percentile(Y[:, [a, b]], 0.2, 0); hi = np.percentile(Y[:, [a, b]], 99.8, 0); pad = 0.05 * (hi - lo)
    ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0]); ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
    ax.set_xlabel(f"PC1 ({100 * expl[a]:.0f}%)", fontsize=style.SIZE_SMALL)
    ax.set_ylabel(f"PC3 ({100 * expl[b]:.0f}%), mostly $\\gamma$", fontsize=style.SIZE_SMALL)
    ax.tick_params(labelsize=style.SIZE_SMALL - 0.5); style.grid_y(ax, zero=False)
    keys = [Line2D([], [], marker="o", ls="", ms=3.0, color=COL[f], label=FNAME.get(f, f.capitalize())) for f in FAMILIES]
    keys.append(Line2D([], [], marker="o", ls="", ms=3.0, color=MIX_COL, label="Mixtures"))
    ax.legend(handles=keys, loc="upper left", bbox_to_anchor=(1.01, 1.02), frameon=False,
              fontsize=style.SIZE_SMALL - 1.0, handletextpad=0.15, labelspacing=0.3, borderaxespad=0)
    # (c)
    ax = fig.add_subplot(gs[2])
    for mixed, col, z in ((True, MIX_COL, 2), (False, ROUTE, 3)):
        d = PR[PR.any_mixture == mixed]
        ax.scatter(d.distance, d.substitution_db, s=1.6, color=col, alpha=0.5 if mixed else 0.7, lw=0,
                   zorder=z, rasterized=True)
    style.grid_y(ax, zero=False)
    ax.text(0.04, 0.97, f"$\\rho$ = {rho:.2f}\nn = {SU['n']:,}", transform=ax.transAxes, ha="left", va="top",
            fontsize=style.SIZE_SMALL - 0.5, color=style.INK)
    ax.set_xlabel("descriptor distance", fontsize=style.SIZE_SMALL)
    ax.set_ylabel("substitution loss (dB)", fontsize=style.SIZE_SMALL)
    ax.set_xlim(0, PR.distance.max() * 1.03); ax.set_ylim(-0.3, PR.substitution_db.max() * 1.05)
    ax.tick_params(labelsize=style.SIZE_SMALL - 0.5)
    ax.legend([Line2D([], [], marker="o", ls="", ms=3, color=ROUTE), Line2D([], [], marker="o", ls="", ms=3, color=MIX_COL)],
              ["two single noises", "a mixture involved"], loc="lower center", bbox_to_anchor=(0.5, 1.0),
              frameon=False, fontsize=style.SIZE_SMALL - 0.5, handletextpad=0.1, borderpad=0.1, labelspacing=0.25)
    for lab, x in (("(a)", 0.005), ("(b)", 0.335), ("(c)", 0.735)):
        fig.text(x, 0.99, lab, fontsize=style.SIZE, fontweight="bold", va="top")
    fig.subplots_adjust(left=0.065, right=0.99, bottom=0.17, top=0.80)
    style.save(fig, "fig2_tip", out=str(OUT))
    rho_s = spearmanr(PR[~PR.any_mixture].distance, PR[~PR.any_mixture].substitution_db)[0]
    print("Fig 2:", A.round(3).to_string(index=False), "\n", SU, "rho singles only", round(rho_s, 3),
          "explained", np.round(expl[:3], 3))


CO_NAMES = ["corr_amount", "corr_scale", "corr_orient", "fine_hv", "marg_var", "imp_frac", "clip_frac", "gamma"]


# ------------------------------------------------------------------ mixtures, per cell
def mixture_arms(D):
    mx = D["S"]["mixtures"]
    z = np.load(R / "cover_ood_tip_k5_extra_cells.npz", allow_pickle=True)
    q = "mixtures"
    for k in ("cond", "dom", "img"):
        assert (z[f"{k}|{q}"].astype(str) == np.asarray(mx[k]).astype(str)).all()
    names = [str(n) for n in z["names"]]; fx = names.index(FIXED); fb = names.index("FBCNN")
    P = np.asarray(mx["P"], float)[:, :36]
    arms = {}
    key = f"dscon+gamma|bank|{q}"
    assert (z[f"{key}|fixed"] == fx).all()
    arms["routing, single-noise refs only"] = z[f"{key}|g"]
    o = np.load(R / "mix_own_pair_cells.npz", allow_pickle=True)       # mix_own_pair.py
    for k in ("cond", "dom", "img"):
        assert (o[k].astype(str) == np.asarray(mx[k]).astype(str)).all()
    assert np.abs(o["all|g"] - z[f"dscon+gamma|cal seen|{q}|g"]).max() < 1e-9
    for m, lab in (("own only", "routing, + own pair refs"), ("all", "routing, + all 45 pairs refs")):
        print(f"  {lab}: FBCNN (37th candidate) chosen on {(o[f'{m}|ch'] == fb).sum()} of {len(P)} mixture cells")
        arms[lab] = o[f"{m}|g"]
    m = np.load(R / "mixtures_scores36.npz", allow_pickle=True)
    assert np.abs(m["P"] - P).max() == 0 and [str(n) for n in m["names"]] == MD.UNION36
    lower = dict(zip([str(x) for x in m["metrics"]], m["lower_better"]))
    for met, lab in (("niqe", "NIQE"), ("clipiqa+", "CLIP-IQA+"), ("sure", "MC-SURE")):
        Sc = np.asarray(m[f"S_{met}"], float)
        ch = Sc.argmin(1) if lower[met] else Sc.argmax(1)
        arms[lab] = P[np.arange(len(P)), ch] - P[:, fx]
    arms["oracle"] = P.max(1) - P[:, fx]
    cond = np.asarray(mx["cond"]).astype(str)
    return arms, cond, np.asarray(mx["dom"]).astype(str), np.asarray(mx["img"]).astype(int)


def subset_rows(arms, cond, dom, img, sel, **extra):
    cs = sorted(set(cond[sel]))
    G = grid([v[sel] for v in arms.values()], dom[sel], img[sel], cond[sel], cs)
    return boot_rows(G, list(arms), n_pairs=len(cs), **extra)


# ------------------------------------------------------------------ Fig. 3
def fig3(D):
    arms, cond, dom, img = mixture_arms(D)
    pairs = [c.split("+") for c in cond]
    rows = subset_rows(arms, cond, dom, img, np.ones(len(cond), bool), subset="all 45 pairs")
    for name, f in STRATA.items():
        sel = np.array([f(a, b) for a, b in pairs])
        rows += subset_rows(arms, cond, dom, img, sel, subset=name)
    T = pd.DataFrame(rows); T.to_csv(R / "fig3_tip_selectors.csv", index=False)

    ARMS = ["routing, + own pair refs", "routing, + all 45 pairs refs", "routing, single-noise refs only",
            "NIQE", "CLIP-IQA+", "MC-SURE"]
    LAB = {"routing, + own pair refs": "routing, + refs of\nthe same pair",
           "routing, + all 45 pairs refs": "routing, + refs of\nall 45 pairs",
           "routing, single-noise refs only": "routing,\nsingle-noise refs only"}
    COLS = {"routing, + own pair refs": ROUTE, "routing, + all 45 pairs refs": "#5DA5D9",
            "routing, single-noise refs only": "#A9CDEB"}
    subsets = ["all 45 pairs", "impulse", "banding or anisotropic", "other"]
    fig, axes = plt.subplots(1, 4, figsize=(W, 2.15), sharey=True)
    for ax, sub in zip(axes, subsets):
        d = T[T.subset == sub].set_index("arm")
        for i, arm in enumerate(ARMS):
            r = d.loc[arm]
            style.bar_ci_h(ax, i, r.value, r.lo, r.hi, color=COLS.get(arm, style.GRID))
        ax.axvline(d.loc["oracle", "value"], color=style.MUTED, lw=0.8, ls=(0, (3, 2)), zorder=2)
        style.grid_x(ax)
        lo = min(d.loc[ARMS, "lo"].min(), 0); hi = max(d.loc[ARMS, "hi"].max(), d.loc["oracle", "value"])
        ax.set_xlim(lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo))
        n = int(d.n_pairs.iloc[0])
        style.title(ax, sub if sub.startswith("all") else f"{sub} ({n})")
        ax.tick_params(labelsize=style.SIZE_SMALL - 0.5)
    axes[0].set_yticks(range(len(ARMS))); axes[0].set_yticklabels([LAB.get(a, a) for a in ARMS])
    axes[0].set_ylim(len(ARMS) - 0.45, -0.55)
    fig.legend([Patch(facecolor=ROUTE, edgecolor="none"), Patch(facecolor=style.GRID, edgecolor="none"),
                Line2D([], [], color=style.MUTED, ls=(0, (3, 2)))],
               ["routing, 1 call", "selection among 36 outputs (36 or 72 calls)", "oracle"], ncol=3,
               loc="lower center", bbox_to_anchor=(0.55, -0.02), frameon=False)
    fig.supxlabel("PSNR gain over the best overall denoiser (dB)", y=0.1, fontsize=style.SIZE)
    fig.subplots_adjust(left=0.165, right=0.99, bottom=0.30, top=0.90, wspace=0.12)
    style.save(fig, "fig3_tip", out=str(OUT))
    print("Fig 3:\n", T.pivot_table(index="arm", columns="subset", values="value").round(2).to_string())
    return arms, cond, dom, img


# ------------------------------------------------------------------ Fig. 4
def fig4(mix):
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    arms, cond, dom, img = mix
    PK = pd.read_csv(R / "param_knn.csv")
    OWN, ALL, SNG = "routing, + own pair refs", "routing, + all 45 pairs refs", "routing, single-noise refs only"
    A = {k: arms[k] for k in (SNG, ALL, OWN, "oracle")}
    T = pd.DataFrame(subset_rows(A, cond, dom, img, np.ones(len(cond), bool), subset="all 45 pairs"))
    T.to_csv(R / "fig4_tip_mixtures.csv", index=False)
    PP = pd.DataFrame({k: pd.Series(v).groupby(cond).mean() for k, v in A.items()})
    PP.to_csv(R / "fig4_tip_mixture_pairs.csv")

    fig = plt.figure(figsize=(W, 3.25))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.02], height_ratios=[1.0, 1.0], wspace=0.30, hspace=0.62)

    def rows_panel(ax, items, title, xmax):
        for y, (lab, g, lo, hi, orc) in enumerate(items):
            style.band(ax, y, 0, orc, height=0.72)
            style.dot_ci(ax, y, g, lo, hi, color=ROUTE, size=3.6, lw=1.0)
            ax.text(xmax * 0.995, y, f"{100 * g / orc:.0f}%", ha="right", va="center",
                    fontsize=style.SIZE_SMALL - 0.5, color=style.MUTED)
        style.grid_x(ax)
        ax.set_yticks(range(len(items))); ax.set_yticklabels([it[0] for it in items])
        ax.set_ylim(len(items) - 0.45, -0.55); ax.set_xlim(-0.1, xmax)
        ax.tick_params(labelsize=style.SIZE_SMALL - 0.5)
        style.title(ax, title)

    # (a) parametric
    ax = fig.add_subplot(gs[0, 0])
    items = []
    for s_, lab in (("S1", "S1  interpolation"), ("S2", "S2  extrapolation up"), ("S3", "S3  extrapolation down")):
        r = PK[(PK.descriptor == "dscon+gamma") & (PK.k == 5) & (PK.split == s_)].iloc[0]
        items.append((lab, r.gain, r.lo, r.hi, r.oracle))
    rows_panel(ax, items, "Single noises, unseen severities", PK[PK.split.isin(["S1", "S2", "S3"])].oracle.max() * 1.16)
    # (b) mixtures, all 45 pairs
    ax = fig.add_subplot(gs[1, 0])
    d = T.set_index("arm"); orc = d.loc["oracle", "value"]
    items = [(lab, d.loc[k, "value"], d.loc[k, "lo"], d.loc[k, "hi"], orc) for k, lab in
             ((SNG, "single-noise refs only"), (ALL, "+ refs of all 45 pairs"), (OWN, "+ refs of the same pair"))]
    rows_panel(ax, items, "Mixtures, all 45 pairs", orc * 1.16)
    ax.set_xlabel("PSNR gain over the best overall denoiser (dB)", fontsize=style.SIZE_SMALL)

    # (c) the pair matrix: above the diagonal + refs of the same pair, below single-noise refs only
    ax = fig.add_subplot(gs[:, 1])
    nf = len(FAMILIES); M = np.full((nf, nf), np.nan)
    for c, row in PP.iterrows():
        i, j = sorted(FAMILIES.index(x) for x in c.split("+"))
        M[i, j] = row[OWN]; M[j, i] = row[SNG]
    cmap = LinearSegmentedColormap.from_list("div", ["#B4410F", "#F2D3C2", "#F2F2F2", "#C6DBEF", "#0B4F8A"])
    lim_lo, lim_hi = np.nanmin(M), np.nanmax(M)
    norm = TwoSlopeNorm(vmin=min(lim_lo, -0.5), vcenter=0.0, vmax=lim_hi)
    im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, norm=norm)
    for i in range(nf):
        ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, color="white", zorder=2))
        for j in range(nf):
            if i == j:
                continue
            v = M[i, j]; rgb = cmap(norm(v))[:3]
            lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
            ax.text(j, i, f"{v:+.1f}" if abs(v) >= 0.05 else "0", ha="center", va="center", fontsize=5.6,
                    color="white" if lum < 0.45 else style.INK, zorder=3)
    ax.plot([-0.5, nf - 0.5], [-0.5, nf - 0.5], color=style.MUTED, lw=0.6, zorder=4)
    lab = [FNAME.get(f, f.capitalize()) for f in FAMILIES]
    ax.set_xticks(range(nf)); ax.set_xticklabels(lab, rotation=45, ha="right", fontsize=style.SIZE_SMALL - 0.5)
    ax.set_yticks(range(nf)); ax.set_yticklabels(lab, fontsize=style.SIZE_SMALL - 0.5)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("Mixtures by pair.  Above the diagonal: + refs of the same pair;\n"
                 "below: single-noise refs only", loc="left", fontsize=style.SIZE_SMALL, color=style.INK, pad=4)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cb.set_label("PSNR gain (dB)", fontsize=style.SIZE_SMALL - 0.5); cb.ax.tick_params(labelsize=style.SIZE_SMALL - 1)
    cb.outline.set_visible(False)

    for lab_, x, y in (("(a)", 0.003, 0.99), ("(b)", 0.003, 0.50), ("(c)", 0.50, 0.99)):
        fig.text(x, y, lab_, fontsize=style.SIZE, fontweight="bold", va="top")
    fig.subplots_adjust(left=0.155, right=0.97, bottom=0.12, top=0.93)
    style.save(fig, "fig4_tip", out=str(OUT))
    print("Fig 4b:", T.round(2).to_string(index=False))


def main():
    D = load()
    fig2(D)
    fig4(fig3(D))


if __name__ == "__main__":
    main()
