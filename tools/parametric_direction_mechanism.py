"""Why extrapolating to milder noise costs more than extrapolating to heavier noise.

Both directions leave the calibrated range by the same number of levels, and on the severity
ordering both mean the same thing in every family, so the asymmetry is not an artefact of how the
levels are numbered. It is a property of the candidates.

Two measurements, both on the cached PSNR tensors.

    boundary substitution   the router that leaves the calibrated range answers with the candidate
                            of the boundary level. Applying the best candidate of severity 3 at
                            3+d, and the best candidate of severity 4 at 4-d, costs different
                            amounts at the same d, and the downward direction always costs more.
    span of each half       how much oracle PSNR the mild half of the scale covers against the
                            severe half. The same number of levels downward is a longer step in
                            quality, which compounds the first effect.

Writes `csv/parametric_direction_mechanism.csv`.
"""
from __future__ import annotations

import os, sys
import numpy as np
import pandas as pd

FINAL = os.path.abspath("..") if os.path.isdir(os.path.join("..", "lib")) else os.getcwd()
os.chdir(FINAL); sys.path.insert(0, os.path.join(FINAL, "lib"))

import loaders as L
import parametric as PA
from noisefp import b2v3_design as G

LABEL = {"Operators": "Classical", "Pretrained": "General-purpose", "Hybrid": "Hybrid"}


def main():
    pd.set_option("display.width", 200, "display.max_columns", 30)
    rows, P, Z13, meta, union = PA.assemble("log")
    tbx = PA._without_excluded(G.toolbox_indices(), union)
    fam = np.asarray(meta["family"]); lvl = np.asarray(meta["level"], int)
    sev = np.where(np.isin(fam, PA.REVERSED_FAMILIES), PA.N_LEVELS + 1 - lvl, lvl)
    fams = sorted(set(fam.tolist()))

    out = []
    for tb, lab in LABEL.items():
        Pc = P[:, tbx[tb]]
        for d in (1, 2, 3):
            for f in fams:
                m = fam == f
                best = lambda k: int(Pc[m & (sev == k)].mean(0).argmax())
                up, dn = 3 + d, 4 - d
                mu, md = m & (sev == up), m & (sev == dn)
                out.append(dict(pool=lab, family=f, distance=d,
                                cost_upward=float((Pc[mu, best(up)] - Pc[mu, best(3)]).mean()),
                                cost_downward=float((Pc[md, best(dn)] - Pc[md, best(4)]).mean())))
    d = pd.DataFrame(out)
    print("boundary substitution cost, mean over the ten families (dB)\n")
    print(d.groupby(["pool", "distance"])[["cost_upward", "cost_downward"]].mean()
          .to_string(float_format=lambda x: f"{x:8.3f}"))

    span = []
    for f in fams:
        m = fam == f
        o = [float(P[m & (sev == k)].max(1).mean()) for k in range(1, PA.N_LEVELS + 1)]
        span.append(dict(family=f, mild_half=o[0] - o[2], severe_half=o[3] - o[5]))
    sp = pd.DataFrame(span)
    print("\noracle PSNR spanned by each half of the severity scale (dB)\n")
    print(sp.to_string(index=False, float_format=lambda x: f"{x:8.2f}"))
    print(f"\n  median: mild half {sp.mild_half.median():.2f}, severe half {sp.severe_half.median():.2f}")

    chg = []
    for tb, lab in LABEL.items():
        Pc = P[:, tbx[tb]]
        for f in fams:
            m = fam == f
            b = [int(Pc[m & (sev == k)].mean(0).argmax()) for k in range(1, PA.N_LEVELS + 1)]
            chg.append(dict(pool=lab, family=f,
                            changes=int(sum(b[i] != b[i + 1] for i in range(PA.N_LEVELS - 1)))))
    ch = pd.DataFrame(chg)
    print("\nhow often the best candidate changes between adjacent severity levels\n")
    print(ch.groupby("pool").changes.agg(["sum", "max"]).to_string())

    d.merge(sp, on="family").merge(ch, on=["pool", "family"]).to_csv(
        os.path.join(FINAL, "csv", "parametric_direction_mechanism.csv"), index=False)
    print(f"\nwritten to {os.path.join(FINAL, 'csv', 'parametric_direction_mechanism.csv')}")


if __name__ == "__main__":
    main()
