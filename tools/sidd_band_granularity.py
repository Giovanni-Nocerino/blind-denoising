"""How many ISO bands should the real references be labelled with?

The published figure uses five bands with hand-chosen edges. The number is arbitrary, so this
chooses it with a rule instead, and the rule never touches the test set.

    grid        k = 1..5 bands, edges at the k-quantiles of the ISO values of the REFERENCES of
                that fold, so the bands carry equal patch counts and no threshold is hand-set.
                The published five fixed edges are carried along as a sixth option, labelled.
    selection   leave-one-camera-out on SIDD Small. The score is the gain over the best single
                candidate chosen on the SAME real references, which is the part of the result the
                default swap cannot explain.
    reporting   the selected k is then applied to the 1,280 SIDD validation blocks, which the
                selection never saw.

Everything reads cached PSNR tensors. No GPU, no re-scoring.
"""
from __future__ import annotations

import os, sys
import numpy as np
import pandas as pd

FINAL = os.path.abspath("..") if os.path.isdir(os.path.join("..", "lib")) else os.getcwd()
os.chdir(FINAL); sys.path.insert(0, os.path.join(FINAL, "lib"))

import loaders as L
import sidd as SD

ARM = "Z13"


def quantile_bands(iso_train, iso_all, k):
    """k equal-count bands, edges from the references of this fold only."""
    if k == 1:
        return np.zeros(len(iso_all), int)
    edges = np.quantile(np.asarray(iso_train, float), np.linspace(0, 1, k + 1)[1:-1])
    return np.searchsorted(edges, np.asarray(iso_all, float), side="right")


def published_bands(iso):
    return np.array([next(n for lo, hi, n in SD.ISO_BANDS if lo <= v <= hi) for v in iso],
                    dtype=object)


def route(D, Sm, cols, train, query_Z, lab_train):
    """Retrieve query_Z against synthetic + the training patches, return the label of each hit."""
    R, lab_i = SD._syn(D, cols)
    lab = np.array([str(D["conds"][D["lib"][c]]) for c in lab_i], dtype=object)
    R = np.concatenate([R, Sm["Z"][train][:, cols]])
    lab = np.concatenate([lab, np.array(["SIDD " + str(b) for b in lab_train], dtype=object)])
    mu, sd = R.mean(0), np.where(R.std(0) < 1e-12, 1.0, R.std(0))
    _, j = SD._nn((query_Z[:, cols] - mu) / sd, (R - mu) / sd)
    return lab[j]


def perf_table(D, Sm, tb, train, lab_train):
    perf = {}
    pf = D["P"][tb][0][:, D["lib"]].mean(axis=(0, 2))
    for i, c in enumerate(D["lib"]):
        perf[str(D["conds"][c])] = pf[i]
    idx = np.flatnonzero(train)
    for b in np.unique(lab_train):
        perf["SIDD " + str(b)] = Sm["P"][tb][idx[lab_train == b]].mean(0)
    return perf


def select(D, Sm, meta, schemes, arm=ARM):
    """Leave-one-camera-out on SIDD Small: the gain each granularity earns above the best single
    candidate chosen on the same references."""
    cols = SD._cols(arm)
    iso = np.asarray(Sm["iso"], float)
    rows = []
    for name, maker in schemes.items():
        acc = {tb: [] for tb in SD.POOLS}
        for cam in meta.camera.unique():
            train = (meta.camera != cam).to_numpy()
            test = np.flatnonzero(~train)
            labels = maker(iso[train], iso)
            landed = route(D, Sm, cols, train, Sm["Z"][test], labels[train])
            for tb in SD.POOLS:
                P = Sm["P"][tb]
                perf = perf_table(D, Sm, tb, train, labels[train])
                ch = np.array([int(perf[l].argmax()) for l in landed])
                fr = int(P[train].mean(0).argmax())
                acc[tb].append(P[test, ch] - P[test, fr])
        for tb in SD.POOLS:
            v = np.concatenate(acc[tb])
            rows.append(dict(scheme=name, pool=L.POOL_LABEL[tb], locv_gain_vs_real_fixed=float(v.mean())))
    return pd.DataFrame(rows)


def report(D, Sm, V, schemes, arm=ARM):
    """Apply each granularity to the validation blocks, with the full 320 patches as references."""
    cols = SD._cols(arm)
    iso = np.asarray(Sm["iso"], float)
    train = np.ones(len(iso), bool)
    rows = []
    for name, maker in schemes.items():
        labels = maker(iso, iso)
        landed = route(D, Sm, cols, train, V["Z"], labels)
        for tb in SD.POOLS:
            P, Pv = Sm["P"][tb], V["P"][tb]
            names = list(D["P"][tb][1])
            fx = int(D["P"][tb][0][:, D["lib"]].mean(axis=(0, 1, 2)).argmax())
            fr = int(P.mean(0).argmax())
            perf = perf_table(D, Sm, tb, train, labels)
            ch = np.array([int(perf[l].argmax()) for l in landed])
            routed = Pv[np.arange(len(Pv)), ch]
            M = np.stack([routed - Pv[:, fx], routed - Pv[:, fr],
                          Pv.max(1) - routed, Pv.max(1) - Pv[:, fr]], 1)
            pt, dr = SD.cluster_boot(M, V["images"])
            lo, hi = SD.ci(dr)
            rows.append(dict(scheme=name, pool=L.POOL_LABEL[tb],
                             n_labels=int(len(np.unique(labels))),
                             real_fixed=names[fr], synthetic_fixed=names[fx],
                             gain_vs_synthetic_fixed=float(pt[0]),
                             gain_vs_real_fixed=float(pt[1]),
                             lo=float(lo[1]), hi=float(hi[1]),
                             significant=not (lo[1] <= 0 <= hi[1]),
                             regret=float(pt[2]), headroom_over_real_fixed=float(pt[3])))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 210, "display.max_columns", 30)
    D = L.load_discrete(scale="log", specialists="v2")
    V = SD.load_validation(D, specialists="v2")
    Sm = SD.load_small(D, specialists="v2")
    rows = pd.read_csv(os.path.join(SD.SIDD, "rows_sidd.csv.gz"))
    meta = (rows[rows.toolbox == "classical_11"].sort_values("source_index")
            .reset_index(drop=True)[["camera", "base_scene", "instance"]])

    schemes = {f"{k} equal-count band" + ("s" if k > 1 else ""):
               (lambda tr, al, k=k: quantile_bands(tr, al, k)) for k in range(1, 6)}
    schemes["5 published edges"] = lambda tr, al: published_bands(al)

    sel = select(D, Sm, meta, schemes)
    print("=== selection: leave-one-camera-out on SIDD Small, gain over the fixed chosen on the "
          "same real references (dB) ===\n")
    piv = sel.pivot(index="scheme", columns="pool", values="locv_gain_vs_real_fixed")
    print(piv.to_string(float_format=lambda x: f"{x:8.3f}"))
    best = piv.idxmax()
    print("\nselected granularity per pool:", dict(best))

    rep = report(D, Sm, V, schemes)
    print("\n=== reported on the 1,280 validation blocks ===\n")
    print(rep[["scheme", "pool", "n_labels", "real_fixed", "gain_vs_synthetic_fixed",
               "gain_vs_real_fixed", "lo", "hi", "significant", "headroom_over_real_fixed"]]
          .to_string(index=False, float_format=lambda x: f"{x:8.3f}"))
    sel.to_csv(os.path.join(FINAL, "csv", "sidd_band_granularity_selection.csv"), index=False)
    rep.to_csv(os.path.join(FINAL, "csv", "sidd_band_granularity.csv"), index=False)
    print(f"\nwritten to {os.path.join(FINAL, 'csv')}")
