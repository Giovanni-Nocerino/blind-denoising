#!/usr/bin/env python3
"""Covering mixtures: add mixture references to the bank, test on UNSEEN pairs. POST-FREEZE estimate.

    python covering_mixtures.py [--descriptor d13]

The paper's remedy for a shifted corruption is covering: put references of that kind in the bank
(JPEG, SIDD). Here the reference mixtures are the scored mixture cells themselves, under a protocol
that never lets a test cell see its own pair or its own domain:

  bank60          the 60 parametric levels only (= route_mixtures.py, 1-NN)
  + mixtures LOPO bank60 + mixture cells of the OTHER nine domains and the OTHER 44 pairs; each
                  reference pair is one condition, its best candidate = best mean PSNR on those cells
  + mixtures LOFO stricter: only reference pairs that share NO family with the test pair

Same folds, same calibration-fixed candidate (from bank60, S_SCUNet_real), same 1-NN rule, same
bootstrap. A real experiment would use mixtures generated on the bank's photographs (31-60) and scored
on the GPU; here the reference photographs are the other domains' test photographs, which keeps the
test photograph and the test pair unseen but is an estimate.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SUB = HERE.parent.parent / "submission"
sys.path[:0] = [str(HERE), str(SUB / "lib"), str(SUB / "tools")]
import mixture_design as MD                                          # noqa: E402
from route_mixtures import load_bank, stratum, STRATA, SENSOR8        # noqa: E402


def main(a):
    import stats as S
    names = MD.UNION36
    P = np.load(HERE / "results" / "mixtures_scores36.npz", allow_pickle=True)["P"]
    Zm = np.load(HERE / "results" / f"desc_{a.descriptor}.npz")["Z"]
    m = pd.DataFrame(MD.load_manifest())
    Pb, Zb, cond, dom = load_bank(names, a.descriptor)
    bconds = sorted(set(cond)); bci = np.array([bconds.index(c) for c in cond])
    pairs = [f"{x}+{y}" for x, y in MD.PAIRS]
    pi = m.pair.map({p: i for i, p in enumerate(pairs)}).values
    famset = [set(p.split("+")) for p in pairs]
    mdom = m.domain_name.values
    arms = ("bank60", "LOPO", "LOFO")
    ch = {k: np.empty(len(m), int) for k in arms}; fixed_i = np.empty(len(m), int)
    nn_is_mix = {k: np.zeros(len(m), bool) for k in arms}
    for dn in sorted(set(dom)):
        tr = dom != dn; trm = mdom != dn
        Rz = Zb[tr]; mu = Rz.mean(0); sd = Rz.std(0); sd = np.where(sd < 1e-12, 1, sd)   # bank-only scaling
        Rb = (Rz - mu) / sd; lab_b = bci[tr]
        best_b = np.array([Pb[tr][lab_b == l].mean(0).argmax() for l in range(len(bconds))])
        fixed = int(Pb[tr].mean(0).argmax())
        Rm = (Zm[trm] - mu) / sd; lab_m = pi[trm]
        best_m = np.array([P[trm][lab_m == l].mean(0).argmax() for l in range(len(pairs))])
        q = np.where(~trm)[0]; Q = (Zm[q] - mu) / sd
        db = (Q ** 2).sum(1)[:, None] - 2 * Q @ Rb.T + (Rb ** 2).sum(1)[None]
        dm = (Q ** 2).sum(1)[:, None] - 2 * Q @ Rm.T + (Rm ** 2).sum(1)[None]
        fixed_i[q] = fixed
        nb = db.argmin(1); ch["bank60"][q] = best_b[lab_b[nb]]
        for arm in ("LOPO", "LOFO"):
            d = dm.copy()
            for j, i in enumerate(q):
                if arm == "LOPO":
                    d[j, lab_m == pi[i]] = np.inf
                else:
                    bad = np.array([bool(famset[l] & famset[pi[i]]) for l in range(len(pairs))])
                    d[j, bad[lab_m]] = np.inf
            nm = d.argmin(1); use_m = d[np.arange(len(q)), nm] < db[np.arange(len(q)), nb]
            ch[arm][q] = np.where(use_m, best_m[lab_m[nm]], best_b[lab_b[nb]])
            nn_is_mix[arm][q] = use_m
    ar = np.arange(len(m))
    df = m[["pair", "fam_a", "fam_b", "domain", "domain_name", "image_id"]].copy()
    df["fixed"] = P[ar, fixed_i]; df["oracle"] = P.max(1)
    for k in arms:
        df[k] = P[ar, ch[k]]; df[k + "_name"] = [names[i] for i in ch[k]]; df[k + "_nn_mix"] = nn_is_mix[k]
    df["stratum"] = [stratum(x, y) for x, y in zip(df.fam_a, df.fam_b)]
    df["img"] = df.groupby("domain_name").image_id.rank(method="dense").astype(int) - 1
    df["pi"] = pi
    df.to_csv(HERE / "results" / f"covering_{a.descriptor}_cells.csv", index=False)
    subsets = {"all 45": np.ones(len(df), bool)}
    subsets.update({f"stratum {s}": (df.stratum == s).values for s in STRATA})
    subsets["sensor/ISP 8 (post hoc)"] = df.pair.isin(SENSOR8).values
    out = []
    for s, msk in subsets.items():
        x = df[msk]; pp = sorted(set(x.pi)); loc = {p: i for i, p in enumerate(pp)}
        cols = [x[k] - x.fixed for k in arms] + [x.LOPO - x.bank60, x.LOFO - x.bank60, x.oracle - x.fixed]
        G = np.full((10, 30, len(pp), len(cols)), np.nan)
        G[x.domain.values, x.img.values, x.pi.map(loc).values] = np.stack(cols, 1)
        pt, dr = S.boot(G)
        labs = [f"{k} - fixed" for k in arms] + ["LOPO - bank60", "LOFO - bank60", "oracle - fixed"]
        r = {"subset": s}
        for j, l in enumerate(labs):
            r[l] = f"{pt[j]:+.2f} [{np.percentile(dr[:, j], 2.5):+.2f}, {np.percentile(dr[:, j], 97.5):+.2f}]"
        r["LOPO nn is mixture"] = x.LOPO_nn_mix.mean(); r["LOFO nn is mixture"] = x.LOFO_nn_mix.mean()
        out.append(r)
    o = pd.DataFrame(out); o.to_csv(HERE / "results" / f"covering_{a.descriptor}_summary.csv", index=False)
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 20)
    print(o.to_string(index=False))
    per = df.assign(**{f"g_{k}": df[k] - df.fixed for k in arms}, gap=df.oracle - df.fixed).groupby("pair")[
        [f"g_{k}" for k in arms] + ["gap"]].mean()
    per["LOPO_top"] = df.groupby("pair").LOPO_name.agg(lambda s: s.value_counts().index[0])
    print(per.loc[SENSOR8].round(2).to_string())
    print("worst bank60 pairs:"); print(per.sort_values("g_bank60").head(8).round(2).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--descriptor", default="d13")
    main(ap.parse_args())
