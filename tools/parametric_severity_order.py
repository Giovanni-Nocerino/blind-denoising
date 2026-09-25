"""The parametric splits re-formed with the levels ordered by severity rather than by parameter.

The six levels of each family are numbered by the value of the varied parameter. For eight families
that runs with severity; for poisson and annular it runs against it - a lower Poisson peak count is
noisier, and annular noise moves to higher frequencies, where there is more of it but it is easier
to remove. So S2, "extrapolation up", tests the MILD end for those two, and S3 tests the severe one.

Nothing has to be regenerated to check what that costs: the per-candidate PSNR of all 18,000 rows is
cached, and the splits are a relabelling of which levels calibrate and which are queried. This
rebuilds the roles from the level index, flips that index for the two reversed families, and runs
the whole parametric table both ways.

    parameter order   what the paper reports; the roles are verified to reproduce the frozen ones
    severity order    level 6 is the most severe in every family

The severity proxy is the per-image oracle PSNR, which falls as a family gets harder, cross-checked
against the median residual variance. Both are in `csv/parametric_level_severity.csv`.
"""
from __future__ import annotations

import os, sys
import numpy as np
import pandas as pd

FINAL = os.path.abspath("..") if os.path.isdir(os.path.join("..", "lib")) else os.getcwd()
os.chdir(FINAL); sys.path.insert(0, os.path.join(FINAL, "lib"))

import loaders as L
import stats as S
import parametric as PA
from noisefp import b2v3_analysis as A
from noisefp import b2v3_design as G

N_LEVELS = 6


def severity_table(rows, P, Z13, meta):
    """Per family and level: median residual variance and mean oracle PSNR, and the direction."""
    fam = np.asarray(meta["family"]); lvl = np.asarray(meta["level"])
    mv, orc = Z13[:, 0], P.max(1)
    out = []
    for f in sorted(set(fam.tolist())):
        m = fam == f
        var = [float(np.median(mv[m & (lvl == k)])) for k in range(1, N_LEVELS + 1)]
        psnr = [float(orc[m & (lvl == k)].mean()) for k in range(1, N_LEVELS + 1)]
        out.append(dict(family=f, reversed=psnr[-1] > psnr[0],
                        **{f"oracle_L{k}": psnr[k - 1] for k in range(1, N_LEVELS + 1)},
                        **{f"var_L{k}": var[k - 1] for k in range(1, N_LEVELS + 1)}))
    return pd.DataFrame(out)


def roles(meta, split, flip):
    """calibration / test / unused per row, from the level index, flipping the reversed families."""
    lvl = np.asarray(meta["level"], int); fam = np.asarray(meta["family"])
    eff = np.where(np.isin(fam, list(flip)), N_LEVELS + 1 - lvl, lvl)
    cal, te = G.SPLITS[split]["calibration"], G.SPLITS[split]["test"]
    return np.where(np.isin(eff, cal), "calibration",
                    np.where(np.isin(eff, te), "test", "unused"))


def run(P, Z13, meta, tbx, flip, n_boot=None):
    """Every split and pool under one level ordering. Domains and photographs resampled jointly."""
    meta = dict(meta)
    records = {}
    for split in G.SPLIT_ORDER:
        meta["split"] = dict(meta["split"]); meta["split"][split] = roles(meta, split, flip)
        photo, n_photo = PA.photo_positions(ROWS, meta)
        per_tb, _ = PA.run_split(P, Z13, meta, split, tbx, False, photo=photo)
        for tb, blocks in per_tb.items():
            records[(split, tb)] = blocks
    bad = A.integrity(P, records, tbx, min_headroom=0.0)
    if bad:
        raise RuntimeError("integrity gates failed:\n  " + "\n  ".join(bad))
    arms = {f"{s}|{tb}": records[(s, tb)] for (s, tb) in records}
    draws = PA.bootstrap_joint(arms, n_photo, n_boot=n_boot or S.N_BOOT)
    return records, draws


def table(records, draws, label):
    out = []
    for tb in G.TOOLBOX_ORDER:
        pt = {s: float(np.concatenate(records[(s, tb)])[:, 1].mean()) for s in G.SPLIT_ORDER}
        hd = {s: float(np.concatenate(records[(s, tb)])[:, 2].mean()) for s in G.SPLIT_ORDER}
        for s in G.SPLIT_ORDER:
            lo, hi = A.ci(draws[f"{s}|{tb}"]["gain_micro"])
            out.append(dict(ordering=label, toolbox=tb, split=s, gain=pt[s], lo=lo, hi=hi,
                            headroom=hd[s], recovered=pt[s] / hd[s] if hd[s] else np.nan))
        e3 = (draws[f"S1|{tb}"]["gain_micro"]
              - 0.5 * (draws[f"S2|{tb}"]["gain_micro"] + draws[f"S3|{tb}"]["gain_micro"]))
        lo, hi = A.ci(e3)
        out.append(dict(ordering=label, toolbox=tb, split="E3",
                        gain=pt["S1"] - 0.5 * (pt["S2"] + pt["S3"]), lo=lo, hi=hi))
    return pd.DataFrame(out)


if __name__ == "__main__":
    pd.set_option("display.width", 200, "display.max_columns", 30)
    ROWS, P, Z13, meta, union = PA.assemble("log")
    tbx = PA._without_excluded(G.toolbox_indices(), union)

    sev = severity_table(ROWS, P, Z13, meta)
    FLIP = set(sev.loc[sev["reversed"], "family"])
    print("severity direction, from the per-image oracle PSNR\n")
    print(sev[["family", "reversed", "oracle_L1", "oracle_L6", "var_L1", "var_L6"]]
          .to_string(index=False, float_format=lambda x: f"{x:9.2f}"))
    print(f"\nreversed families: {sorted(FLIP)}\n")
    sev.to_csv(os.path.join(FINAL, "csv", "parametric_level_severity.csv"), index=False)

    # the parameter ordering must reproduce the frozen roles exactly, or the rest means nothing
    for s in G.SPLIT_ORDER:
        if not (roles(meta, s, set()) == np.asarray(meta["split"][s])).all():
            raise SystemExit(f"{s}: rebuilt roles differ from the frozen ones")
    print("roles rebuilt from the level index reproduce the frozen split exactly\n")

    res = []
    for label, flip in (("parameter order", set()), ("severity order", FLIP)):
        rec, dr = run(P, Z13, meta, tbx, flip)
        res.append(table(rec, dr, label))
    d = pd.concat(res, ignore_index=True)
    piv = d.pivot_table(index=["toolbox", "split"], columns="ordering",
                        values="gain", sort=False)[["parameter order", "severity order"]]
    piv["delta"] = piv["severity order"] - piv["parameter order"]
    print(piv.to_string(float_format=lambda x: f"{x:8.3f}"))
    print()
    print(d[d.ordering == "severity order"][["toolbox", "split", "gain", "lo", "hi", "headroom",
                                             "recovered"]]
          .to_string(index=False, float_format=lambda x: f"{x:8.3f}"))
    d.to_csv(os.path.join(FINAL, "csv", "parametric_severity_order.csv"), index=False)
    print(f"\nwritten to {os.path.join(FINAL, 'csv')}")
