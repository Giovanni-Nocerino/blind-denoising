"""Why routing loses on SIDD: split the deficit into a label effect and a partition effect.

Library = synthetic calibration conditions + SIDD Small (labelled by ISO band), arm Z13.
For every validation block the router retrieves a reference, and the reference's label carries
a candidate: the argmax of mean PSNR over the SIDD Small patches of that band (or over the
synthetic cell for a synthetic reference).

Write g_i for the group a query lands in (its retrieved label). Then, exactly,

    routed - fixed  =  [ group_oracle - fixed ]  +  [ routed - group_oracle ]
                         (b) what the partition is worth   (a) what the label costs

where group_oracle gives every query the single candidate that maximises mean PSNR over the
queries that actually landed in its group.  (b) isolates the partition: if it is <= 0 the groups
the router produces do not separate blocks that want different denoisers, whatever you label
them with. (a) isolates the label: how much of the partition's value the estimated label throws
away.

Second measurement, on SIDD Small alone, where the ISO is known: leave-one-camera-out band
recognition. Does the descriptor put a real patch in its own ISO band?

Third: bootstrap over each band's patches, to see how stable that band's argmax is.
"""
from __future__ import annotations

import os, sys
import numpy as np
import pandas as pd

FINAL = os.path.abspath("..") if os.path.isdir(os.path.join("..", "lib")) else os.getcwd()
os.chdir(FINAL); sys.path.insert(0, os.path.join(FINAL, "lib"))

import loaders as L
import sidd as SD
from z13_final import NAMES13

ARM = "Z13"
SEED = 20260922


def build(D, V, Sm, arm=ARM):
    """Reproduce the covering() dispatch for library = synthetic + SIDD Small."""
    cols = SD._cols(arm)
    R, lab_i = SD._syn(D, cols)
    lab = np.array([str(D["conds"][D["lib"][c]]) for c in lab_i], dtype=object)
    R = np.concatenate([R, Sm["Z"][:, cols]])
    lab = np.concatenate([lab, np.array(["SIDD " + b for b in Sm["band"]], dtype=object)])

    perf = {tb: {} for tb in SD.POOLS}
    for tb in SD.POOLS:
        pf = D["P"][tb][0][:, D["lib"]].mean(axis=(0, 2))
        for i, c in enumerate(D["lib"]):
            perf[tb][str(D["conds"][c])] = pf[i]
        for b in np.unique(Sm["band"]):
            perf[tb]["SIDD " + b] = Sm["P"][tb][Sm["band"] == b].mean(0)

    mu, sd = R.mean(0), np.where(R.std(0) < 1e-12, 1.0, R.std(0))
    _, j = SD._nn((V["Z"][:, cols] - mu) / sd, (R - mu) / sd)
    return lab[j], perf


def decompose(D, V, landed, perf):
    out = []
    for tb in SD.POOLS:
        names = list(D["P"][tb][1])
        Psyn = D["P"][tb][0][:, D["lib"]]
        fx = int(Psyn.mean(axis=(0, 1, 2)).argmax())
        Pv = V["P"][tb]
        n = len(Pv)

        choice = np.array([int(perf[tb][l].argmax()) for l in landed])
        routed = Pv[np.arange(n), choice]
        fixed = Pv[:, fx]

        grp_oracle = np.empty(n)
        grp = []
        for g in pd.unique(landed):
            m = landed == g
            c_lab = int(perf[tb][g].argmax())
            c_best = int(Pv[m].mean(0).argmax())
            grp_oracle[m] = Pv[m, c_best]
            grp.append(dict(pool=L.POOL_LABEL[tb], group=g, n=int(m.sum()),
                            label_candidate=names[c_lab], group_best=names[c_best],
                            agrees=c_lab == c_best,
                            label_mean=float(Pv[m, c_lab].mean()),
                            group_best_mean=float(Pv[m, c_best].mean()),
                            fixed_mean=float(fixed[m].mean())))

        out.append(dict(
            pool=L.POOL_LABEL[tb], n_blocks=n, fixed=names[fx],
            n_groups=int(len(pd.unique(landed))),
            total=float((routed - fixed).mean()),
            partition_value_b=float((grp_oracle - fixed).mean()),
            label_cost_a=float((routed - grp_oracle).mean()),
            share_dispatched_elsewhere=float((choice != fx).mean()),
            share_real_reference=float(np.mean([str(x).startswith("SIDD") for x in landed])),
        ))
    return pd.DataFrame(out), pd.DataFrame([r for tb in [0] for r in grp]) if False else None


def group_table(D, V, landed, perf):
    rows = []
    for tb in SD.POOLS:
        names = list(D["P"][tb][1])
        Psyn = D["P"][tb][0][:, D["lib"]]
        fx = int(Psyn.mean(axis=(0, 1, 2)).argmax())
        Pv = V["P"][tb]
        for g in pd.unique(landed):
            m = landed == g
            c_lab = int(perf[tb][g].argmax()); c_best = int(Pv[m].mean(0).argmax())
            rows.append(dict(pool=L.POOL_LABEL[tb], group=str(g), n=int(m.sum()),
                             label_candidate=names[c_lab], group_best=names[c_best],
                             agrees=bool(c_lab == c_best),
                             label_vs_fixed=float((Pv[m, c_lab] - Pv[m, fx]).mean()),
                             best_vs_fixed=float((Pv[m, c_best] - Pv[m, fx]).mean())))
    return pd.DataFrame(rows).sort_values(["pool", "n"], ascending=[True, False])


def band_recognition(D, Sm, arm=ARM):
    """Leave-one-camera-out: is a real patch retrieved into its own ISO band?"""
    cols = SD._cols(arm)
    rows_meta = pd.read_csv(os.path.join(SD.SIDD, "rows_sidd.csv.gz"))
    small = (rows_meta[rows_meta.toolbox == "classical_11"]
             .sort_values("source_index").reset_index(drop=True))
    if "camera" not in small.columns:
        return None, None
    cam = small.camera.values
    Z = Sm["Z"][:, cols]; band = np.asarray(Sm["band"])
    pred = np.empty(len(Z), dtype=object)
    for c in np.unique(cam):
        te, tr = cam == c, cam != c
        mu, sd = Z[tr].mean(0), np.where(Z[tr].std(0) < 1e-12, 1.0, Z[tr].std(0))
        _, j = SD._nn((Z[te] - mu) / sd, (Z[tr] - mu) / sd)
        pred[te] = band[tr][j]
    acc = pd.DataFrame(dict(camera=cam, true=band, pred=pred))
    conf = pd.crosstab(acc.true, acc.pred)
    per_cam = acc.groupby("camera").apply(lambda d: (d.true == d.pred).mean())
    return acc, dict(overall=float((acc.true == acc.pred).mean()),
                     per_camera=per_cam, confusion=conf)


def label_stability(D, Sm, n_boot=2000, seed=SEED):
    """How often does a band's argmax survive a resample of that band's patches?"""
    rng = np.random.default_rng(seed)
    rows = []
    for tb in SD.POOLS:
        names = list(D["P"][tb][1])
        for b in np.unique(Sm["band"]):
            m = Sm["band"] == b
            P = Sm["P"][tb][m]
            k = int(P.mean(0).argmax())
            pick = rng.integers(0, len(P), size=(n_boot, len(P)))
            arg = P[pick].mean(1).argmax(1)
            top = pd.Series([names[a] for a in arg]).value_counts(normalize=True)
            mean = P.mean(0)
            order = np.argsort(-mean)
            rows.append(dict(pool=L.POOL_LABEL[tb], band=b, n_patches=int(m.sum()),
                             label=names[k], margin_dB=float(mean[order[0]] - mean[order[1]]),
                             runner_up=names[order[1]],
                             p_label_survives=float((arg == k).mean()),
                             n_distinct_winners=int(len(top))))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 220, "display.max_columns", 40)
    D = L.load_discrete(scale="log", specialists="v2")
    V = SD.load_validation(D, specialists="v2")
    Sm = SD.load_small(D, specialists="v2")
    landed, perf = build(D, V, Sm)

    dec, _ = decompose(D, V, landed, perf)
    print("\n=== exact decomposition, library = synthetic + SIDD Small, Z13 ===\n")
    print(dec.to_string(index=False, float_format=lambda x: f"{x:9.4f}"))

    gt = group_table(D, V, landed, perf)
    print("\n=== per landing group (groups with >= 20 blocks) ===\n")
    print(gt[gt.n >= 20].to_string(index=False, float_format=lambda x: f"{x:8.3f}"))

    acc, br = band_recognition(D, Sm)
    if br is not None:
        print(f"\n=== leave-one-camera-out ISO band recognition on SIDD Small ===\n")
        print(f"overall accuracy {br['overall']:.3f}  (chance from the marginal: "
              f"{(pd.Series(acc.true).value_counts(normalize=True) ** 2).sum():.3f})")
        print("\nper camera:\n", br["per_camera"].to_string())
        print("\nconfusion (rows = true band):\n", br["confusion"].to_string())

    st = label_stability(D, Sm)
    print("\n=== stability of each band's label under a bootstrap of its patches ===\n")
    print(st.to_string(index=False, float_format=lambda x: f"{x:8.3f}"))

    out = os.path.join(FINAL, "csv")
    os.makedirs(out, exist_ok=True)
    dec.to_csv(os.path.join(out, "sidd_ab_decomposition.csv"), index=False)
    gt.to_csv(os.path.join(out, "sidd_ab_groups.csv"), index=False)
    st.to_csv(os.path.join(out, "sidd_band_label_stability.csv"), index=False)
    if br is not None:
        acc.to_csv(os.path.join(out, "sidd_band_recognition.csv"), index=False)
    print(f"\nwritten to {out}")
