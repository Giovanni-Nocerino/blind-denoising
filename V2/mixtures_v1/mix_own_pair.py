#!/usr/bin/env python3
"""Which mixture references help a mixture query? Post-freeze, exploratory (2 Dec 2026).

    TIP=1 python mix_own_pair.py      # -> results/mix_own_pair.csv, _pairs.csv, _cells.npz

The TIP bank (singles + mix cal + JPEG alone cal + SIDD Small), dscon + gamma, 5-NN, pool 37,
fixed S_SCUNet_real, own domain excluded: the routing of cover_ood.py, restricted to the mixture
queries, with four choices of calibration mixture references for a query of pair p:
    none      no calibration mixtures
    others    the 44 pairs other than p          (= "cal unseen" in cover_ood)
    own only  pair p alone
    all       all 45 pairs                       (= "cal seen" in cover_ood)
Gate: "all" and "others" reproduce cover_ood_tip_k5_extra.csv cell by cell.
"""
from __future__ import annotations
import os, sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
os.environ.setdefault("TIP", "1")
sys.path.insert(0, str(HERE))
import cover_ood as CO                                               # noqa: E402
import stats as ST                                                   # noqa: E402

K, KEY = 5, "DS_gamma"
REFS = ["singles", "mix cal", "JPEG alone cal", "SIDD Small"]
MODES = ["none", "others", "own only", "all"]


def main():
    S = CO.add_extra(CO.add_calibration(CO.add_jstrong(CO.add_fbcnn(CO.assemble()))), ["gamma"])
    Q = S["mixtures"]; n = len(Q["P"])
    G = {m: np.full(n, np.nan) for m in MODES}; O = np.full(n, np.nan)
    C = {m: np.full(n, -1) for m in MODES}
    for fold in sorted(set(S["singles"]["dom"])):
        parts = [(rs, np.where(S[rs]["dom"] != fold)[0]) for rs in REFS]
        pr = parts[0][1]
        mu = S["singles"][KEY][pr].mean(0); sd = S["singles"][KEY][pr].std(0); sd = np.where(sd < 1e-12, 1, sd)
        fixed = int(S["singles"]["P"][pr].mean(0).argmax())
        Rz = np.concatenate([(S[rs][KEY][k] - mu) / sd for rs, k in parts])
        Rlab = np.concatenate([S[rs]["label"][k] for rs, k in parts]).astype(str)
        Rset = np.concatenate([[rs] * len(k) for rs, k in parts])
        Pref = np.concatenate([S[rs]["P"][k] for rs, k in parts])
        labs = sorted(set(Rlab)); li = np.array([labs.index(l) for l in Rlab])
        Lmean = np.array([Pref[li == l].mean(0) for l in range(len(labs))])
        r2 = (Rz ** 2).sum(1); mix = Rset == "mix cal"
        qi = np.where(Q["dom"] == fold)[0]
        Qs = (Q[KEY][qi] - mu) / sd; D2 = r2[None] - 2 * Qs @ Rz.T
        own = Q["label"][qi].astype(str)[:, None] == Rlab[None, :]
        P = Q["P"][qi]; ar = np.arange(len(qi))
        for m in MODES:
            ex = {"none": mix[None, :] & np.ones_like(own), "others": mix[None, :] & own,
                  "own only": mix[None, :] & ~own, "all": np.zeros_like(own)}[m]
            D = np.where(ex, np.inf, D2)
            nk = np.argpartition(D, K - 1, 1)[:, :K]
            ch = Lmean[li[nk]].mean(1).argmax(1)
            G[m][qi] = P[ar, ch] - P[:, fixed]; C[m][qi] = ch
        O[qi] = P.max(1) - P[:, fixed]

    z = np.load(HERE / "results" / "cover_ood_tip_k5_extra_cells.npz", allow_pickle=True)
    for m, b in (("all", "cal seen"), ("others", "cal unseen")):
        d = np.abs(G[m] - z[f"dscon+gamma|{b}|mixtures|g"]).max()
        assert d < 1e-9, f"gate: {m} differs from cover_ood {b} by {d}"
    print("[gate] 'all' and 'others' reproduce cover_ood (cal seen / cal unseen) cell by cell")
    np.savez(HERE / "results" / "mix_own_pair_cells.npz", **{f"{m}|g": G[m] for m in MODES},
             **{f"{m}|ch": C[m] for m in MODES}, cond=Q["cond"], dom=Q["dom"], img=Q["img"])
    print("FBCNN (index 36) chosen:", {m: int((C[m] == 36).sum()) for m in MODES})

    doms = sorted(set(Q["dom"])); di = np.array([doms.index(x) for x in Q["dom"]])
    cs = sorted(set(Q["cond"])); ci = np.array([cs.index(x) for x in Q["cond"]])
    A = np.full((len(doms), Q["img"].max() + 1, len(cs), len(MODES) + 1), np.nan)
    for j, v in enumerate([G[m] for m in MODES] + [O]):
        A[di, Q["img"], ci, j] = v
    pt, dr = ST.boot(A)
    rows = [dict(references=m, gain=pt[j], lo=ST.ci(dr[:, j])[0], hi=ST.ci(dr[:, j])[1])
            for j, m in enumerate(MODES + ["oracle"])]
    d = dr[:, MODES.index("own only")] - dr[:, MODES.index("all")]
    rows.append(dict(references="own only - all", gain=pt[2] - pt[3], lo=ST.ci(d)[0], hi=ST.ci(d)[1]))
    T = pd.DataFrame(rows); T.to_csv(HERE / "results" / "mix_own_pair.csv", index=False)
    print(T.round(3).to_string(index=False))

    pp = pd.DataFrame({m: pd.Series(G[m]).groupby(Q["cond"]).mean() for m in MODES})
    pp["oracle"] = pd.Series(O).groupby(Q["cond"]).mean()
    pp.to_csv(HERE / "results" / "mix_own_pair_pairs.csv")
    pd.set_option("display.width", 200)
    print(pp.round(2).sort_values("oracle", ascending=False).to_string())
    print("pairs where own only beats all by > 0.05:", int((pp["own only"] - pp["all"] > 0.05).sum()),
          "| all beats own only by > 0.05:", int((pp["all"] - pp["own only"] > 0.05).sum()))


if __name__ == "__main__":
    main()
