#!/usr/bin/env python3
"""One call against K: the Z13 router versus every reference-free proxy, per pool.

    python specialists_v2/compare_arms.py

Arms, all scored on the same cells and the same frozen PSNR:
    calibration-fixed   0 extra calls, the candidate that is best on the calibration conditions
    Z13 1-NN routing    1 call,  log/asinh, k = 1, the frozen leave-one-domain-out protocol
    <proxy>             K calls, run everything and keep what the proxy likes best
    sure                2K calls, Monte-Carlo SURE, the estimator of the quantity we rank by
    oracle              the ceiling, not a method

Paired bootstrap over content domains and image identities, 2000 replicates, the 26-condition
suite held together - the same resampling the discrete study uses.
"""
from __future__ import annotations
import os, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (ROOT / "discrete_z13", ROOT / "zerotrain_zoo" / "src", ROOT / "rewrite" / "src", HERE):
    sys.path.insert(0, str(p))

import z13_analysis as Z                                              # noqa: E402
import analyze_v2 as A                                                # noqa: E402

SCORES = HERE / "results" / "nr_scores"
POOL_TB = {"specialists_v2": "specialists_14", "classical_11": "classical_11",
           "sota_8": "sota_8", "mixed_best_18": "mixed_best_18"}


def load_pool(pool, doms):
    fs = [SCORES / f"scores_{pool}_{d}.npz" for d in doms]
    if not all(f.exists() for f in fs):
        return None
    parts = [np.load(f, allow_pickle=True) for f in fs]
    keys = [str(x) for x in parts[0]["metrics"]]
    low = {k: bool(v) for k, v in zip(keys, parts[0]["lower_better"])}
    low["sure"] = True
    S = {k: np.stack([p[f"S_{k}"] for p in parts]) for k in keys}
    return np.stack([p["PSNR"] for p in parts]), S, low, [str(x) for x in parts[0]["names"]]


def router(D, tb, P_pool):
    """fixed and routed PSNR per (domain, image, condition), from the frozen protocol."""
    nd, ni, nc = D["Z"].shape[0], D["Z"].shape[2], len(D["novel"])
    fixed = np.empty((nd, nc, ni)); routed = np.empty_like(fixed)
    for td in range(nd):
        f = Z.fold(D, tb, td)
        Pq = f["Pq"].reshape(nc, ni, -1)
        routed[td] = np.take_along_axis(Pq, f["hard"].reshape(nc, ni)[..., None], -1)[..., 0]
        fixed[td] = Pq[..., f["fixed"]]
    return fixed.transpose(0, 2, 1), routed.transpose(0, 2, 1)       # -> (dom, img, cond)


def main():
    import run_all
    doms = run_all.domains()
    D = Z.load(str(ROOT / "discrete_z13" / "cache"), scale="log")
    _, P1, P2, _ = A.load_both(scale="log")

    for pool, tb in POOL_TB.items():
        got = load_pool(pool, doms)
        if got is None:
            print(f"\n=== {pool}: not scored yet, skipped ==="); continue
        P, S, low, names = got                                        # P: (10, 26, 30, K)
        if pool == "specialists_v2":
            D["P"][tb] = (P2, D["P"][tb][1])
        fixed, routed = router(D, tb, P)
        Pc = P.transpose(0, 2, 1, 3)                                  # (dom, img, cond, K)
        oracle = Pc.max(-1)

        arms = [("calibration-fixed", fixed, "0"), ("Z13 1-NN routing", routed, "1")]
        for k in S:
            s = S[k].transpose(0, 2, 1, 3)
            sel = s.argmin(-1) if low[k] else s.argmax(-1)
            arms.append((k, np.take_along_axis(Pc, sel[..., None], -1)[..., 0],
                         "2K" if k == "sure" else "K"))
        arms.append(("oracle", oracle, "-"))

        gains = np.stack([a[1] - fixed for a in arms], -1)
        point, draws = Z.boot(gains, n_boot=2000)
        hard_i = 1
        print(f"\n=== {pool}  ({len(names)} candidates) ===")
        print(f"{'arm':20s}{'calls':>6s}{'PSNR':>9s}{'gain':>9s}{'95% CI':>19s}"
              f"{'vs router':>12s}{'=oracle':>9s}")
        for i, (nm, val, calls) in enumerate(arms):
            lo, hi = Z.ci(draws[:, i]) if i else (0.0, 0.0)
            d = draws[:, i] - draws[:, hard_i]
            dlo, dhi = Z.ci(d)
            vs = "" if i == hard_i else f"{d.mean():+.3f}"
            star = "" if i in (0, hard_i) or (dlo <= 0 <= dhi) else ("+" if d.mean() > 0 else "-")
            hit = (val >= oracle - 1e-9).mean()
            print(f"{nm:20s}{calls:>6s}{val.mean():9.3f}{point[i]:+9.3f}"
                  f"  [{lo:+.3f},{hi:+.3f}]{vs:>10s}{star:1s}{hit:9.3f}")


if __name__ == "__main__":
    main()
