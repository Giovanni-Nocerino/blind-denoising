#!/usr/bin/env python3
"""Mixture gain by noise family, dscon vs dscon+gamma, bank references. Post-freeze (1 Dec 2026).

    python mix_by_family.py      # results/mix_by_family_bank.csv, figures/mix_by_family_bank.png

A mixture counts for both of its component families. Routers: dscon 1-NN (the paper's), dscon+gamma
1-NN and 5-NN (mean label PSNR over the 5 neighbours). Gain over calibration-fixed, pool of 37; 95% CI
from the usual bootstrap restricted to the family's pairs; the difference is paired.
"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import knn_bank as K                                                   # route(), boot(), data, descriptors

FAMS = ["gaussian", "laplacian", "uniform", "poisson", "speckle", "impulse", "correlated", "banding", "anisotropic", "annular"]
ROUTERS = [("dscon, 1-NN (paper)", "dscon (7)", 1), ("dscon+gamma, 1-NN", "dscon+gamma (8)", 1), ("dscon+gamma, 5-NN", "dscon+gamma (8)", 5)]


def main():
    G = {name: K.route(*K.V[d], True, k, "mean label PSNR")[0] for name, d, k in ROUTERS}
    cm, dm, im = K.cm, K.dm, K.im
    fx = K.c["dscon|bank|mixtures|fixed"]; orc = K.Pm.max(1) - K.Pm[np.arange(len(fx)), fx]
    comp = np.array([p.split("+") for p in cm])
    rows = []
    for f in FAMS:
        m = (comp == f).any(1)
        r = dict(family=f, pairs=len(set(cm[m])), oracle=orc[m].mean())
        for name, _, _ in ROUTERS:
            e = K.boot(G[name][m], dm[m], im[m], cm[m]); r[name] = e[0]; r[name + " lo"] = e[1]; r[name + " hi"] = e[2]
        e = K.boot(G[ROUTERS[2][0]][m] - G[ROUTERS[0][0]][m], dm[m], im[m], cm[m])
        r["delta (gamma 5-NN - dscon 1-NN)"] = e[0]; r["delta lo"] = e[1]; r["delta hi"] = e[2]
        rows.append(r)
    df = pd.DataFrame(rows); df.to_csv("results/mix_by_family_bank.csv", index=False)
    pd.set_option("display.width", 250)
    print(df[["family", "pairs", "oracle"] + [n for n, _, _ in ROUTERS] + ["delta (gamma 5-NN - dscon 1-NN)", "delta lo", "delta hi"]].round(2).to_string(index=False))

    # the losses the means hide: per pair (mean over its 300 cells, with its own bootstrap CI) and per cell
    tail = []
    for name, _, _ in ROUTERS:
        g = G[name]; pp = []
        for p in sorted(set(cm)):
            m = cm == p; e = K.boot(g[m], dm[m], im[m], cm[m]); pp.append((p, e[0], e[1], e[2]))
        pp = pd.DataFrame(pp, columns=["pair", "gain", "lo", "hi"])
        pp.to_csv(f"results/mix_pairs_bank_{name.split(',')[0].replace('+', '_')}_{name.split(', ')[1][:4].strip()}.csv", index=False)
        tail.append(dict(router=name, mean=g.mean(), pairs_sig_negative=int((pp.hi < 0).sum()), pairs_negative=int((pp.gain < 0).sum()),
                         worst_pair=f"{pp.loc[pp.gain.idxmin(), 'pair']} {pp.gain.min():+.2f}",
                         cells_below_0=(g < 0).mean(), cells_below_minus1=(g < -1).mean(), cells_below_minus3=(g < -3).mean(),
                         p05=np.percentile(g, 5), p01=np.percentile(g, 1)))
    print(pd.DataFrame(tail).round(3).to_string(index=False))
    pd.DataFrame(tail).to_csv("results/mix_tail_bank.csv", index=False)

    # pair matrix of the difference
    d = pd.Series(G[ROUTERS[2][0]] - G[ROUTERS[0][0]]).groupby(cm).mean()
    M = np.full((len(FAMS), len(FAMS)), np.nan)
    for p, v in d.items():
        a, b = p.split("+"); M[FAMS.index(a), FAMS.index(b)] = M[FAMS.index(b), FAMS.index(a)] = v

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.6), constrained_layout=True, gridspec_kw=dict(width_ratios=[1.25, 1]))
    y = np.arange(len(FAMS))
    a1.barh(y, df.oracle, color="#e6e6e6", height=.7, label="oracle")
    for (name, _, _), col, mk, off in zip(ROUTERS, ["#0072B2", "#E69F00", "#D55E00"], ["o", "s", "D"], [-.22, 0, .22]):
        a1.errorbar(df[name], y + off, xerr=[df[name] - df[name + " lo"], df[name + " hi"] - df[name]], fmt=mk, color=col,
                    ms=6, lw=1.2, capsize=0, label=name)
    a1.axvline(0, color="#333333", lw=.8)
    a1.set_yticks(y); a1.set_yticklabels([f"{f} ({n})" for f, n in zip(df.family, df.pairs)]); a1.invert_yaxis()
    a1.set_xlabel("gain over fixed on the mixtures containing the family (dB), 95% CI")
    a1.set_title("mixtures by noise family, bank references (family (number of pairs))", fontsize=10)
    a1.legend(frameon=False, fontsize=8, loc="lower right"); a1.grid(axis="x", color="#eeeeee"); a1.set_axisbelow(True)
    for s in ("top", "right"): a1.spines[s].set_visible(False)
    lim = np.nanmax(np.abs(M))
    h = a2.imshow(M, cmap="RdBu", vmin=-lim, vmax=lim)
    for i in range(len(FAMS)):
        for j in range(len(FAMS)):
            if np.isfinite(M[i, j]):
                a2.text(j, i, f"{M[i, j]:+.1f}", ha="center", va="center", fontsize=7, color="white" if abs(M[i, j]) > .6 * lim else "#222222")
    a2.set_xticks(range(len(FAMS))); a2.set_xticklabels(FAMS, rotation=45, ha="right", fontsize=8)
    a2.set_yticks(range(len(FAMS))); a2.set_yticklabels(FAMS, fontsize=8)
    a2.set_title("per pair: dscon+gamma 5-NN minus dscon 1-NN (dB); blank = pair not in the benchmark", fontsize=9)
    fig.colorbar(h, ax=a2, shrink=.8, label="dB")
    fig.savefig("results/figures/mix_by_family_bank.png", dpi=170)


if __name__ == "__main__":
    main()
