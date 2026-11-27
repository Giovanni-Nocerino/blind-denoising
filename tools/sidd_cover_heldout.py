"""Covering the hole with a held-out camera, and with a held-out camera AND base scene.

The covering result the paper reports is SIDD Small (references) against the SIDD sRGB validation
blocks (queries). Those are disjoint image sets, but the validation blocks carry no camera or ISO
metadata, so neither a leave-one-camera-out nor a scene control can be run there. Both are run here
instead, on SIDD Small itself, where the metadata exists.

    camera out      references are the synthetic library plus the patches of the other four
                    cameras; queries are the held-out camera.
    strict          also drops every patch of the query's base scene, so the router can neither
                    have seen the camera nor the scene.

A reimplementation of `code/sidd/ooc_sidd.ipynb` section 3 against the current pipeline: specialists
v2 and `loaders.EXCLUDED_CANDIDATES` applied, which the stored `raw/sidd/3_cover_*.csv` predate.
Baseline is the synthetic calibration-fixed candidate, as everywhere else; the fixed chosen on the
real references alone is reported beside it, since that is the one a practitioner holds once the
references are collected. Resampling unit is the SIDD scene instance, cluster bootstrap.
"""
from __future__ import annotations

import os, sys
import numpy as np
import pandas as pd

FINAL = os.path.abspath("..") if os.path.isdir(os.path.join("..", "lib")) else os.getcwd()
os.chdir(FINAL); sys.path.insert(0, os.path.join(FINAL, "lib"))

import loaders as L
import sidd as SD

LIBS = ("synthetic", "synthetic + SIDD Small", "SIDD Small only")


def meta_of(Sm):
    rows = pd.read_csv(os.path.join(SD.SIDD, "rows_sidd.csv.gz"))
    m = (rows[rows.toolbox == "classical_11"].sort_values("source_index")
         .reset_index(drop=True)[["camera", "base_scene", "instance", "iso"]])
    if len(m) != len(Sm["Z"]):
        raise RuntimeError(f"{len(m)} metadata rows against {len(Sm['Z'])} descriptors")
    m["band"] = Sm["band"]
    return m


def build(D, Sm, cols, kind, train):
    """Reference bank, labels, and the label -> candidate table, for one fold."""
    parts_R, parts_lab = [], []
    perf = {tb: {} for tb in SD.POOLS}
    if kind != "SIDD Small only":
        R, lab_i = SD._syn(D, cols)
        parts_R.append(R)
        parts_lab.append(np.array([str(D["conds"][D["lib"][c]]) for c in lab_i], dtype=object))
        for tb in SD.POOLS:
            pf = D["P"][tb][0][:, D["lib"]].mean(axis=(0, 2))
            for i, c in enumerate(D["lib"]):
                perf[tb][str(D["conds"][c])] = pf[i]
    if kind != "synthetic":
        bands = np.asarray(Sm["band"])[train]
        parts_R.append(Sm["Z"][train][:, cols])
        parts_lab.append(np.array(["SIDD " + b for b in bands], dtype=object))
        idx = np.flatnonzero(train)
        for tb in SD.POOLS:
            for b in np.unique(bands):
                perf[tb]["SIDD " + b] = Sm["P"][tb][idx[bands == b]].mean(0)
    return np.concatenate(parts_R), np.concatenate(parts_lab), perf


def cover(D, Sm, meta, strict: bool, arm="Z13"):
    cols = SD._cols(arm)
    groups = meta.groupby(["camera", "base_scene"]) if strict else meta.groupby("camera")
    out = []
    for key, g in groups:
        cam = key[0] if isinstance(key, tuple) else key
        train = (meta.camera != cam).to_numpy()
        if strict:
            train = train & (meta.base_scene != g.base_scene.iloc[0]).to_numpy()
        test = g.index.to_numpy()
        for kind in LIBS:
            R, lab, perf = build(D, Sm, cols, kind, train)
            mu, sd = R.mean(0), np.where(R.std(0) < 1e-12, 1.0, R.std(0))
            d1, j = SD._nn((Sm["Z"][test][:, cols] - mu) / sd, (R - mu) / sd)
            rec = pd.DataFrame(dict(idx=test, camera=cam, library=kind, d1=d1,
                                    retrieved=lab[j], instance=meta.instance.values[test]))
            for tb in SD.POOLS:
                P = Sm["P"][tb]
                fx = int(D["P"][tb][0][:, D["lib"]].mean(axis=(0, 1, 2)).argmax())
                fr = int(P[train].mean(0).argmax())        # best single on the real references
                ch = np.array([int(perf[tb][l].argmax()) for l in lab[j]])
                routed = P[test, ch]
                rec[f"gain_{tb}"] = routed - P[test, fx]
                rec[f"gain_vs_real_fixed_{tb}"] = routed - P[test, fr]
                rec[f"regret_{tb}"] = P[test].max(1) - routed
            out.append(rec)
    return pd.concat(out, ignore_index=True)


def summarise(C, protocol):
    rows = []
    for tb in SD.POOLS:
        for col, name in ((f"gain_{tb}", "gain vs synthetic fixed"),
                          (f"gain_vs_real_fixed_{tb}", "gain vs fixed on the real references"),
                          (f"regret_{tb}", "regret vs oracle")):
            W = C.pivot(index="idx", columns="library", values=col)[list(LIBS)]
            clus = C.drop_duplicates("idx").set_index("idx").loc[W.index, "instance"].values
            pt, dr = SD.cluster_boot(W.values, clus)
            lo, hi = SD.ci(dr)
            for i, lib in enumerate(LIBS):
                rows.append(dict(protocol=protocol, pool=L.POOL_LABEL[tb], metric=name,
                                 library=lib, value=float(pt[i]), lo=float(lo[i]),
                                 hi=float(hi[i]), n_patches=int(len(W)),
                                 n_instances=int(len(set(clus)))))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 200, "display.max_columns", 30)
    D = L.load_discrete(scale="log", specialists="v2")
    Sm = SD.load_small(D, specialists="v2")
    meta = meta_of(Sm)
    print(f"{len(meta)} patches, {meta.camera.nunique()} cameras, "
          f"{meta.base_scene.nunique()} base scenes, {meta.instance.nunique()} scene instances")
    print(f"SIDD Small metrics for the specialists: {Sm['specialists_metrics']}\n")

    allC, allS = [], []
    for strict, name in ((False, "camera out"), (True, "camera and scene out")):
        C = cover(D, Sm, meta, strict)
        C["protocol"] = name
        S = summarise(C, name)
        allC.append(C); allS.append(S)
        print(f"=== {name} ===")
        print(S[S.metric != "regret vs oracle"]
              .pivot_table(index=["pool", "metric"], columns="library", values="value")
              [list(LIBS)].to_string(float_format=lambda x: f"{x:8.3f}"))
        print()
    out = pd.concat(allS, ignore_index=True)
    out.to_csv(os.path.join(FINAL, "csv", "sidd_cover_heldout.csv"), index=False)
    pd.concat(allC, ignore_index=True).to_csv(
        os.path.join(FINAL, "csv", "sidd_cover_heldout_rows.csv"), index=False)
    print("with intervals, library = synthetic + SIDD Small:\n")
    q = out[out.library == "synthetic + SIDD Small"]
    print(q[["protocol", "pool", "metric", "value", "lo", "hi", "n_instances"]]
          .to_string(index=False, float_format=lambda x: f"{x:8.3f}"))
    print(f"\nwritten to {os.path.join(FINAL, 'csv')}")
