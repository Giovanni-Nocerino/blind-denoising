"""Ablation tables for the discrete suite: where does the gain come from?

    python z13_ablation.py

Two breakdowns of the SAME quantity the main analysis reports - Z13 `hard` gain over the
calibration-fixed denoiser, and the oracle headroom that was available:

    by_family.csv   one row per (toolbox, degradation family)
    by_domain.csv   one row per (toolbox, content domain)

Both carry the RECOVERED FRACTION with its own paired interval, which is what the ablation is
actually about: of the dB that were on the table, how many were taken.

The learned arms are not computed here. They cost ~95% of the main run (45 logistic fits per
fold) and play no part in this question, so this script reuses `z13_analysis.fold` and stops
there - seconds instead of twelve minutes.

RESAMPLING, and why the two tables are not directly comparable:
  by_family  the unit is the content domain AND the image identity, exactly as in main.csv;
             only the condition set is restricted to the family.
  by_domain  conditioning on a domain removes it as a resampling unit, so the interval comes
             from resampling the 30 IMAGE IDENTITIES inside that domain. It is a
             within-domain interval: it answers "how sure are we about THIS domain", not
             "how much do domains differ from each other".
"""
from __future__ import annotations
import argparse, os, sys, time

import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import z13_analysis as A

N_BOOT, SEED = 5000, 20260916
t0 = time.time()
def log(m): print(f"[{time.time()-t0:7.1f}s] {m}", flush=True)


def paired_draws(gain, head, n_boot, seed, resample_domains=True):
    """gain, head: (n_dom, n_img, n_cond). Point estimates plus paired draw vectors.

    The condition suite is averaged FIRST, so it is held together as one object, and gain and
    headroom are drawn on the SAME resampled rows - which is what lets the recovered fraction
    carry an interval instead of being a ratio of two independent ones.
    """
    rng = np.random.default_rng(seed)
    nd, ni = gain.shape[0], gain.shape[1]
    g, h = gain.mean(2), head.mean(2)
    di = rng.integers(0, nd, size=(n_boot, nd)) if resample_domains else None
    ii = rng.integers(0, ni, size=(n_boot, ni))
    G, H = np.empty(n_boot), np.empty(n_boot)
    rows = np.arange(nd)
    for b in range(n_boot):
        r = di[b] if resample_domains else rows
        G[b] = g[np.ix_(r, ii[b])].mean()
        H[b] = h[np.ix_(r, ii[b])].mean()
    return float(g.mean()), float(h.mean()), G, H


def summarise(point_g, point_h, G, H, min_head=.05):
    lo, hi = A.ci(G)
    hlo, hhi = A.ci(H)
    out = dict(hard_db=point_g, hard_lo=lo, hard_hi=hi,
               oracle_headroom_db=point_h, headroom_lo=hlo, headroom_hi=hhi)
    if point_h > min_head:
        r = G / np.where(H > min_head, H, np.nan)
        r = r[np.isfinite(r)]
        rlo, rhi = A.ci(r)
        out.update(recovered=point_g / point_h, recovered_lo=rlo, recovered_hi=rhi)
    else:
        out.update(recovered=np.nan, recovered_lo=np.nan, recovered_hi=np.nan)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="per-family and per-domain ablation, discrete suite")
    ap.add_argument("--cache", default=os.path.join(HERE, "cache"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--scale", choices=["none", "log"], default="log")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args(argv)
    a.out = a.out or os.path.join(HERE, "results" if a.scale == "none" else "results_log")
    os.makedirs(a.out, exist_ok=True)

    D = A.load(a.cache, a.scale)
    conds, novel, domains = np.array(D["conds"]), D["novel"], D["domains"]
    fam = A.family_of(conds)[novel]
    n_dom, n_img, n_cond = D["Z"].shape[0], D["Z"].shape[2], len(novel)
    log(f"{n_dom} domains x {n_cond} novel conditions x {n_img} images")

    fam_rows, dom_rows = [], []
    for tb in D["toolboxes"]:
        gain = np.zeros((n_dom, n_img, n_cond))
        head = np.zeros((n_dom, n_img, n_cond))
        for td in range(n_dom):
            f = A.fold(D, tb, td)
            Pq = f["Pq"]
            base = Pq[:, f["fixed"]]
            routed = Pq[np.arange(len(Pq)), f["hard"]]
            gain[td] = (routed - base).reshape(n_cond, n_img).T
            head[td] = (Pq.max(1) - base).reshape(n_cond, n_img).T
        log(f"  {tb}: 10 folds done")

        for fm in sorted(set(fam)):
            m = fam == fm
            pg, ph, G, H = paired_draws(gain[:, :, m], head[:, :, m], a.n_boot, SEED)
            fam_rows.append(dict(toolbox=tb, family=fm, n_conditions=int(m.sum()),
                                 **summarise(pg, ph, G, H)))
        for td, dom in enumerate(domains):
            pg, ph, G, H = paired_draws(gain[td:td + 1], head[td:td + 1], a.n_boot, SEED,
                                        resample_domains=False)
            dom_rows.append(dict(toolbox=tb, domain=dom, n_conditions=n_cond, n_images=n_img,
                                 **summarise(pg, ph, G, H)))

    F = pd.DataFrame(fam_rows); F.to_csv(os.path.join(a.out, "by_family.csv"), index=False)
    Dm = pd.DataFrame(dom_rows); Dm.to_csv(os.path.join(a.out, "by_domain.csv"), index=False)
    log(f"wrote by_family.csv ({len(F)} rows) and by_domain.csv ({len(Dm)} rows)")

    for tb in D["toolboxes"]:
        s = Dm[Dm.toolbox == tb].sort_values("recovered", ascending=False)
        b_, w_ = s.iloc[0], s.iloc[-1]
        log(f"  {tb:24s} best {b_.domain:16s} {100*b_.recovered:4.0f}%   "
            f"worst {w_.domain:16s} {100*w_.recovered:4.0f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
