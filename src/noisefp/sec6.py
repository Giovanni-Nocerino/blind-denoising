"""Results: does routing beat fixed selection, and when.

    python -m noisefp.sec6 --out outputs/sec6

Two figures, both from the cached descriptor tensor and the frozen PSNR tensors. No denoiser runs.

    fig_results_forest    gain over fixed, per toolbox, with a paired bootstrap over content domains
    fig_headroom          realised gain against the oracle headroom that was available

Aggregation. Two numbers are reported for every toolbox and they are not interchangeable:
  micro  - mean over every evaluated cell; dominated by whichever families have most conditions
  macro  - mean within each primitive family, then mean over families; mixtures excluded
The macro number is the one comparable across benchmarks, because the parametric suite contains no
mixtures and weights its families equally by construction.

The bootstrap resamples CONTENT DOMAINS, not cells: the ten domains are the independent unit, and
the thirty images inside one domain are not thirty independent draws.

The parametric suite is a placeholder here: its point estimates exist but were produced before the
indexing fix was re-verified, and no bootstrap was run on them. They are drawn hollow, without
intervals, and must not be read as results until recomputed.
"""
from __future__ import annotations
import argparse, json, os
import numpy as np

BLUE, VERM, GREEN, PURPLE = "#0072B2", "#D55E00", "#009E73", "#CC79A7"
GREY, INK = "#9a9a9a", "#333333"
TB_STYLE = {"Operators":   (BLUE,   "o"),
            "Specialists": (VERM,   "s"),
            "Hybrid":      (GREEN,  "^"),
            "Pretrained":  (PURPLE, "D")}

#: Point estimates carried over from the pre-fix analysis. No intervals, not re-verified.
B2_PLACEHOLDER = {"Operators": 1.643, "Hybrid": 1.633, "Pretrained": 0.175}


def router(Z, idx, P, lib, nov, n_img, n_dom):
    """Per-domain lists of (condition index, gain over fixed, oracle headroom) on novel conditions."""
    per_dom = []
    for t in range(n_dom):
        tr = [k for k in range(n_dom) if k != t]
        raw = Z[np.ix_(tr, lib)][..., idx].reshape(-1, len(idx))
        ref_cond = np.tile(np.repeat(lib, n_img), len(tr))
        mu, sd = raw.mean(0), raw.std(0); sd = np.where(sd < 1e-9, 1.0, sd)
        R = (raw - mu) / sd
        Pc = P[np.ix_(tr, lib)]
        best_of = {c: int(Pc[:, j].mean(axis=(0, 1)).argmax()) for j, c in enumerate(lib)}
        fixed = int(Pc.mean(axis=(0, 1, 2)).argmax())
        rows = []
        for ci in nov:
            for ii in range(n_img):
                q = (Z[t, ci, ii][idx] - mu) / sd
                cand = best_of[ref_cond[int(((R - q) ** 2).sum(1).argmin())]]
                rows.append((ci,
                             P[t, ci, ii, cand] - P[t, ci, ii, fixed],
                             P[t, ci, ii].max() - P[t, ci, ii, fixed]))
        per_dom.append(np.array(rows, dtype=float))
    return per_dom


def aggregate(per_dom, fam_of, col=1):
    """(micro, macro-over-primitive-families) for one bootstrap replicate of the domain list."""
    allrows = np.concatenate(per_dom)
    micro = float(allrows[:, col].mean())
    fam = np.array([fam_of[int(c)] for c in allrows[:, 0]])
    prim = [f for f in np.unique(fam) if f != "mixture"]
    macro = float(np.mean([allrows[fam == f, col].mean() for f in prim]))
    return micro, macro


def boot(per_dom, fam_of, col=1, n=2000, seed=0):
    rng = np.random.default_rng(seed); D = len(per_dom)
    mic, mac = [], []
    for _ in range(n):
        pick = [per_dom[i] for i in rng.integers(0, D, D)]
        a, b = aggregate(pick, fam_of, col); mic.append(a); mac.append(b)
    p = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    m = aggregate(per_dom, fam_of, col)
    return dict(micro=m[0], micro_lo=p(mic)[0], micro_hi=p(mic)[1],
                macro=m[1], macro_lo=p(mac)[0], macro_hi=p(mac)[1])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/sec6")
    ap.add_argument("--sec3", default="outputs/sec3")
    ap.add_argument("--n-images", type=int, default=30)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args(argv)

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt, pandas as pd
    from noisefp import bench
    from noisefp.z17 import REPRESENTATIONS
    os.makedirs(a.out, exist_ok=True)
    plt.rcParams.update({"savefig.dpi": 300, "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": INK, "ytick.color": INK,
                         "axes.grid": True, "grid.alpha": .18, "grid.linewidth": .5,
                         "figure.facecolor": "white"})

    z = np.load(f"{a.sec3}/z17.npz", allow_pickle=True)
    Z = z["Z"][:, :, :a.n_images]; n_img = Z.shape[2]
    doms, conds, lib, nov = bench.axes()
    idx = REPRESENTATIONS["Z13"]
    fam_of = {i: bench.family(c) for i, c in enumerate(conds)}

    d = bench.frozen(); zn = list(d["zoo_neural"])
    TB = {"Operators":   d["P_classical"][:, :, :n_img],
          "Specialists": d["P_neural"][:, :, :n_img, 0:14],
          "Pretrained":  d["P_neural"][:, :, :n_img, 16:24]}
    mb = bench.mixed_best()
    if mb is not None:
        TB["Hybrid"] = mb[0][:, :, :n_img]
    TB = {k: TB[k] for k in ["Operators", "Specialists", "Hybrid", "Pretrained"] if k in TB}

    rows, fam_rows = [], []
    for tb, P in TB.items():
        pd_ = router(Z, idx, P, lib, nov, n_img, len(doms))
        g = boot(pd_, fam_of, col=1, n=a.n_boot)
        o = boot(pd_, fam_of, col=2, n=a.n_boot)
        rows.append(dict(toolbox=tb, **{f"gain_{k}": v for k, v in g.items()},
                         **{f"oracle_{k}": v for k, v in o.items()}))
        allrows = np.concatenate(pd_)
        fam = np.array([fam_of[int(c)] for c in allrows[:, 0]])
        for f in np.unique(fam):
            m = fam == f
            fam_rows.append(dict(toolbox=tb, family=f, n_cells=int(m.sum()),
                                 gain=float(allrows[m, 1].mean()),
                                 headroom=float(allrows[m, 2].mean())))
        print(f"  {tb:12s} micro {g['micro']:+.3f} [{g['micro_lo']:+.3f},{g['micro_hi']:+.3f}]  "
              f"macro {g['macro']:+.3f} [{g['macro_lo']:+.3f},{g['macro_hi']:+.3f}]  "
              f"oracle macro {o['macro']:+.3f}", flush=True)
    R = pd.DataFrame(rows); R.to_csv(f"{a.out}/6_1_main_table.csv", index=False)
    FR = pd.DataFrame(fam_rows); FR.to_csv(f"{a.out}/6_3_per_family.csv", index=False)

    # ---------------------------------------------------------------- forest plot
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    y, labels = [], []
    pos = 0.0
    for tb in TB:
        r = R[R.toolbox == tb].iloc[0]
        col, mk = TB_STYLE[tb]
        ax.errorbar(r.gain_macro, pos, xerr=[[r.gain_macro - r.gain_macro_lo],
                                             [r.gain_macro_hi - r.gain_macro]],
                    fmt=mk, ms=6, color=col, ecolor=col, elinewidth=1.6, capsize=3, zorder=3)
        ax.plot(r.oracle_macro, pos, marker="|", ms=11, color=GREY, zorder=2)
        y.append(pos); labels.append(f"{tb}  ·  discrete"); pos -= 1
        if tb in B2_PLACEHOLDER:
            ax.plot(B2_PLACEHOLDER[tb], pos, marker=mk, ms=6, mfc="white", mec=col, mew=1.3,
                    zorder=3)
            y.append(pos); labels.append(f"{tb}  ·  parametric"); pos -= 1
        pos -= .45
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=8)
    ax.set_ylim(pos + .6, 1.0)
    ax.set_xlabel("gain over fixed selection (dB), family-macro")
    ax.set_title("(a)  Blind routing improves over fixed selection", loc="left", fontsize=9, pad=8)
    from matplotlib.lines import Line2D
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="none", color=INK, ms=5.5, label="discrete suite, 95% CI"),
        Line2D([], [], marker="o", ls="none", mfc="white", mec=INK, mew=1.3, ms=5.5,
               label="parametric suite — placeholder, no CI"),
        Line2D([], [], marker="|", ls="none", color=GREY, ms=9, label="oracle headroom")],
        frameon=False, fontsize=7, loc="lower right", handletextpad=.4)
    fig.tight_layout(); fig.savefig(f"{a.out}/fig_results_forest.pdf")
    fig.savefig(f"{a.out}/fig_results_forest.png", dpi=200); plt.close(fig)

    # ---------------------------------------------------------------- headroom vs realised gain
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    lim = max(FR.headroom.max(), FR.gain.max()) * 1.08
    lo = min(0, FR.gain.min() * 1.15)
    ax.plot([0, lim], [0, lim], color=GREY, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(lim * .985, lim * .945, "100% of oracle", ha="right", va="top", fontsize=7,
            color="#777777", rotation=0)
    ax.axhline(0, color=INK, lw=.9, zorder=1)
    for tb in TB:
        col, mk = TB_STYLE[tb]
        s = FR[(FR.toolbox == tb) & (FR.family != "mixture")]
        ax.scatter(s.headroom, s.gain, s=34, marker=mk, facecolor=col, edgecolor="white",
                   linewidth=.6, alpha=.9, zorder=3, label=tb)
        for n_, (_, r) in enumerate(s.iterrows()):
            if r.family in ("impulse", "banding") or r.headroom > 4:
                dy = 7 if (r.gain > r.headroom * .78) else -9      # dodge the diagonal, not the axis
                ax.annotate(r.family, (r.headroom, r.gain), textcoords="offset points",
                            xytext=(7, dy), fontsize=6.6, color="#555555")
    ax.set_xlim(-.15, lim); ax.set_ylim(lo, lim)
    ax.set_xlabel("oracle headroom available (dB)")
    ax.set_ylabel("realised routing gain (dB)")
    ax.set_title("(b)  Routing gain follows the complementarity that is there to exploit",
                 loc="left", fontsize=9, pad=8)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", handletextpad=.3, borderpad=.2)
    fig.tight_layout(); fig.savefig(f"{a.out}/fig_headroom.pdf")
    fig.savefig(f"{a.out}/fig_headroom.png", dpi=200); plt.close(fig)

    json.dump({"config": vars(a), "b2_status": "placeholder point estimates, no CI, not re-verified"},
              open(f"{a.out}/summary.json", "w"), indent=1, default=str)
    print(f"written {a.out}/fig_results_forest.pdf and {a.out}/fig_headroom.pdf")


if __name__ == "__main__":
    main()
