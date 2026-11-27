#!/usr/bin/env python3
"""Specialists v2 vs v1 on the discrete suite: content-overlap diagnostic and routing.

    python specialists_v2/analyze_v2.py            # from the repository root or from here

Two questions, kept apart on purpose.

1. Was v1 advantaged by content overlap? v1 was trained on ImageNette church images, so compare,
   for each specialist on its OWN calibration condition, the v2-v1 change on church against the
   change on the other nine content domains. The contrast is within model and within condition, so
   the training budget (which also changed) cancels; what is left is content.

2. Does the routing result survive the toolbox swap? The frozen discrete protocol, unchanged:
   leave-one-content-domain-out, standardisation and the condition -> best-denoiser table and the
   calibration-fixed baseline fitted on the nine training domains and the 14 calibration conditions
   only, evaluation on the 26 held-out conditions; paired bootstrap over content domains and image
   identities, 5000 replicates. The descriptor, the references and the retrieval are identical in
   both runs - only the PSNR values the selection is scored against change.

The learned arms and the NIQE arm are not rerun here: the first are out of the paper, the second
would need every v2 candidate output re-scored by NIQE.
"""
from __future__ import annotations
import os, sys

import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "discrete_z13"))
sys.path.insert(0, os.path.join(ROOT, "zerotrain_zoo", "src"))
sys.path.insert(0, os.path.join(ROOT, "rewrite", "src"))

import z13_analysis as Z                                   # noqa: E402

TB = "specialists_14"
V2 = os.path.join(HERE, "results", "tensors", "discrete_specialists_v2.npz")


def load_both(scale="log"):
    D = Z.load(os.path.join(ROOT, "discrete_z13", "cache"), scale=scale)
    P1, names = D["P"][TB]
    z = np.load(V2, allow_pickle=True)
    n2 = [str(x) for x in z["names"]]
    if n2 != list(names):
        raise SystemExit(f"column order differs:\n v1 {list(names)}\n v2 {n2}")
    if [str(x) for x in z["domains"]] != list(D["domains"]) or \
       [str(x) for x in z["conditions"]] != list(D["conds"]):
        raise SystemExit("the v2 tensor is indexed on a different domain or condition order")
    P2 = np.asarray(z["P"], float)
    if P2.shape != P1.shape or not np.isfinite(P2).all():
        raise SystemExit(f"v2 tensor {P2.shape} vs v1 {P1.shape}")
    return D, P1, P2, list(names)


# ------------------------------------------------------------------ 1. content overlap
def content_overlap(D, P1, P2, names, out):
    conds, doms = D["conds"], D["domains"]
    own = [conds.index(n[2:]) for n in names]
    ch = doms.index("church")
    oth = [d for d in range(len(doms)) if d != ch]
    rows = []
    for m, c in enumerate(own):
        d_ch = P2[ch, c, :, m].mean() - P1[ch, c, :, m].mean()
        d_ot = float(np.mean([P2[d, c, :, m].mean() - P1[d, c, :, m].mean() for d in oth]))
        rows.append(dict(model=names[m], condition=conds[c],
                         v1_own=P1[:, c, :, m].mean(), v2_own=P2[:, c, :, m].mean(),
                         delta_church=d_ch, delta_others=d_ot, others_minus_church=d_ot - d_ch))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(out, "content_overlap.csv"), index=False)
    print("\n=== 1. content overlap: v2 - v1 on each specialist's own condition ===")
    print(T[["model", "v1_own", "v2_own", "delta_church", "delta_others",
             "others_minus_church"]].to_string(index=False, float_format=lambda x: f"{x:7.3f}"))
    m = T.others_minus_church
    print(f"\nmean(others - church) = {m.mean():+.3f} dB   "
          f"[{m.min():+.3f}, {m.max():+.3f}] over the 14 specialists, "
          f"{int((m > 0).sum())}/14 positive")
    print("positive everywhere means v1's edge was content-specific: it shrinks on the family v1 "
          "was trained on and only there.")
    return T


# ------------------------------------------------------------------ 2. routing
def routing(D, P1, P2, out, n_boot=Z.N_BOOT):
    n_dom, n_img = D["Z"].shape[0], D["Z"].shape[2]
    n_cond = len(D["novel"])
    res = {}
    for tag, P in (("v1", P1), ("v2", P2)):
        D["P"][TB] = (P, D["P"][TB][1])
        vals = np.empty((n_dom, n_img, n_cond, 3))        # fixed, routed, oracle
        acc, fixed_names = [], []
        for td in range(n_dom):
            f = Z.fold(D, TB, td)
            Pq = f["Pq"].reshape(n_cond, n_img, -1)
            sel = f["hard"].reshape(n_cond, n_img)
            oracle = Pq.max(-1)
            routed = np.take_along_axis(Pq, sel[..., None], -1)[..., 0]
            fixed = Pq[..., f["fixed"]]
            vals[td] = np.stack([fixed, routed, oracle], -1).transpose(1, 0, 2)
            acc.append((routed >= oracle - 1e-9).mean())
            fixed_names.append(D["P"][TB][1][f["fixed"]])
        gains = vals - vals[..., :1]
        point, draws = Z.boot(gains, n_boot=n_boot)
        res[tag] = dict(point=point, draws=draws, level=vals.mean(axis=(0, 1, 2)),
                        acc=float(np.mean(acc)), fixed=fixed_names, gains=gains)

    print("\n=== 2. routing on the 26 held-out conditions, specialists toolbox ===")
    rows = []
    for tag in ("v1", "v2"):
        r = res[tag]
        for i, arm in enumerate(["calibration-fixed", "Z13 1-NN routing", "oracle"]):
            lo, hi = Z.ci(r["draws"][:, i]) if i else (0.0, 0.0)
            rows.append(dict(toolbox=tag, arm=arm, psnr=r["level"][i], gain=r["point"][i],
                             lo=lo, hi=hi))
        rows.append(dict(toolbox=tag, arm="routed / oracle (share of cells)", psnr=np.nan,
                         gain=r["acc"], lo=np.nan, hi=np.nan))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(out, "routing_v1_v2.csv"), index=False)
    print(T.to_string(index=False, float_format=lambda x: f"{x:7.3f}"))

    d = res["v2"]["draws"][:, 1] - res["v1"]["draws"][:, 1]
    lo, hi = Z.ci(d)
    print(f"\ngain over calibration-fixed: v1 {res['v1']['point'][1]:+.3f} dB, "
          f"v2 {res['v2']['point'][1]:+.3f} dB")
    print(f"difference v2 - v1 (same bootstrap draws): {d.mean():+.3f} dB [{lo:+.3f}, {hi:+.3f}]")
    print(f"regret vs oracle: v1 {res['v1']['point'][2] - res['v1']['point'][1]:.3f} dB, "
          f"v2 {res['v2']['point'][2] - res['v2']['point'][1]:.3f} dB")
    print("fixed baseline picked per fold, v1:", sorted(set(res["v1"]["fixed"])))
    print("                               v2:", sorted(set(res["v2"]["fixed"])))
    return T


def main():
    out = os.path.join(HERE, "results")
    os.makedirs(out, exist_ok=True)
    D, P1, P2, names = load_both()
    content_overlap(D, P1, P2, names, out)
    routing(D, P1, P2, out)
    print(f"\nwritten: {out}/content_overlap.csv, {out}/routing_v1_v2.csv")


if __name__ == "__main__":
    main()
