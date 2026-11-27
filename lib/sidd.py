"""SIDD: real sensor noise, and what the router does when the query leaves the calibrated envelope.

This is not a headline result and must not be written as one. The descriptor is calibrated on
synthetic conditions; SIDD blocks are real photographs from five phones at known ISO. The point of
the section is the SIZE and the DIRECTION of the failure: on real noise the router loses to the
best fixed candidate, and loses several times less than the level-only heuristic that a practitioner
would otherwise use. A method that degrades gracefully outside its envelope is a different claim
from one that works there, and only the first is being made.

    arms            Z13 (all thirteen coordinates) and `level-only` (marg_var and sig_slope alone,
                    the NLF-style baseline a practitioner would reach for)
    references      the synthetic library: 14 calibration conditions, all ten content domains
    queries         1280 SIDD sRGB validation blocks, or 320 SIDD Small patches
    baselines       `synthetic fixed` (best on the synthetic calibration set, which is what a
                    deployed system would have chosen) and `SIDD-hindsight fixed` (best on SIDD,
                    unavailable in practice, quoted to show what the fixed choice costs)
    resampling      cluster bootstrap over SIDD IMAGES - blocks of one image are not independent

Covering the hole: the same routing with SIDD Small patches added to the library as extra
references labelled by ISO band. It answers "would a handful of real references fix this", and the
answer is most of it. With the v2 specialists this requires SIDD Small to be rescored on GPU; until
that lands the specialists row is computed with the v1 metrics and is LABELLED, never quoted.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

import loaders as L
from d13_final import z13_from_z17, NAMES13

SIDD = os.path.join(L.RAW, "sidd")
VAL = os.path.join(SIDD, "validation_cache")
SMALL = os.path.join(SIDD, "small_cache")
SMALL_HASH = "07383e83774f"
N_BOOT, SEED = 5000, 20260917
ISO_BANDS = [(0, 200, "iso<=200"), (201, 640, "iso320-640"), (641, 1000, "iso800-1000"),
             (1001, 2000, "iso1600-2000"), (2001, 10 ** 9, "iso>=3200")]
POOLS = ("classical_11", "specialists_14", "sota_8", "mixed_best_18")
#: Hybrid joined on 22 Sep 2026: its five missing candidates (S_SwinIR_s15/s25/s50,
#: S_NAFNet_SIDD_w32, adaptive_median_w7) were scored on both SIDD query sets on GPU.
ARMS = {"Z13": None, "level-only": ["marg_var", "sig_slope"]}


def _cols(arm):
    return list(range(len(NAMES13))) if ARMS[arm] is None else [NAMES13.index(c) for c in ARMS[arm]]


def cluster_boot(V, clusters, n_boot=N_BOOT, seed=SEED):
    """Ratio-of-sums bootstrap over clusters: resample images, not blocks."""
    V = np.atleast_2d(np.asarray(V, float).T).T
    u, inv = np.unique(clusters, return_inverse=True)
    Sm = np.zeros((len(u), V.shape[1])); C = np.zeros(len(u))
    np.add.at(Sm, inv, V); np.add.at(C, inv, 1)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(u), size=(n_boot, len(u)))
    return V.mean(0), Sm[pick].sum(1) / C[pick].sum(1)[:, None]


def ci(d):
    return np.percentile(d, 2.5, axis=0), np.percentile(d, 97.5, axis=0)


def load_validation(D, specialists="v2"):
    """1280 sRGB validation blocks: descriptors, per-candidate PSNR, and the image clusters."""
    z = np.load(os.path.join(VAL, "validation_z17.npz"), allow_pickle=True)
    ids = [str(x) for x in z["ids"]]; h = str(z["hash"])
    Z = z13_from_z17(np.asarray(z["Z17"], float), D["scale"])
    P = {}
    for tb in POOLS:
        names = list(D["P"][tb][1])
        P[tb] = np.stack([np.load(os.path.join(VAL, f"metrics_{n}_{h}.npz"))["psnr"]
                          for n in names], 1)
        if P[tb].shape != (len(ids), len(names)) or not np.isfinite(P[tb]).all():
            raise RuntimeError(f"{tb}: SIDD validation PSNR {P[tb].shape} is not (1280, K) finite")
    if specialists == "v2":
        v = np.load(os.path.join(SIDD, "sidd_validation.npz"), allow_pickle=True)
        if [str(x) for x in v["names"]] != list(D["P"]["specialists_14"][1]):
            raise RuntimeError("the v2 SIDD tensor lists the specialists in another order")
        vid = [str(x) for x in v["ids"]]
        if vid != ids:
            order = {b: a for a, b in enumerate(vid)}
            if set(vid) != set(ids):
                raise RuntimeError("the v2 SIDD tensor covers different blocks")
            P["specialists_14"] = np.asarray(v["P"], float)[[order[i] for i in ids]]
        else:
            P["specialists_14"] = np.asarray(v["P"], float)
    images = np.array([i.split("_block_")[0] for i in ids])
    return dict(Z=Z, P=P, ids=ids, images=images, hash=h,
                noisy_psnr=np.asarray(z["noisy_psnr"], float), specialists=specialists)


def load_small(D, specialists="v1"):
    """320 SIDD Small patches: descriptors, per-candidate PSNR, ISO band labels."""
    zp = os.path.join(SIDD, "sidd_z17.npz")
    if not os.path.exists(zp):
        return None
    Z = z13_from_z17(np.load(zp, allow_pickle=True)["Z17"], D["scale"])
    rows = pd.read_csv(os.path.join(SIDD, "rows_sidd.csv.gz"))
    small = rows[rows.toolbox == "classical_11"].sort_values("source_index").reset_index(drop=True)
    if len(small) != len(Z):
        raise RuntimeError(f"SIDD Small: {len(small)} rows against {len(Z)} descriptors")
    band = small.iso.map(lambda v: next(n for lo, hi, n in ISO_BANDS if lo <= v <= hi)).values
    P = {}
    for tb in POOLS:
        names = list(D["P"][tb][1])
        P[tb] = np.stack([np.load(os.path.join(SMALL, f"metrics_{n}_{SMALL_HASH}.npz"))["psnr"]
                          for n in names], 1)
    used = "v1"
    pend = os.path.join(L.RAW, "pending", "sidd_small_v2", "sidd_small_v2.npz")
    if specialists == "v2" and os.path.exists(pend):
        v = np.load(pend, allow_pickle=True)
        if [str(x) for x in v["names"]] != list(D["P"]["specialists_14"][1]):
            raise RuntimeError("the v2 SIDD Small tensor lists the specialists in another order")
        P["specialists_14"] = np.asarray(v["P"], float)
        used = "v2"
    return dict(Z=Z, P=P, band=band, iso=small.iso.values, specialists_metrics=used)


def _syn(D, cols):
    """The synthetic reference bank: 14 calibration conditions on all ten domains."""
    A = D["Z"][:, D["lib"]][..., cols]
    R = A.transpose(1, 0, 2, 3).reshape(-1, len(cols))
    lab = np.repeat(np.arange(len(D["lib"])), D["Z"].shape[0] * D["Z"].shape[2])
    return R, lab


def _nn(Q, R, block=64):
    idx = np.empty(len(Q), int); d = np.empty(len(Q))
    for i in range(0, len(Q), block):
        d2 = ((Q[i:i + block, None] - R[None]) ** 2).sum(-1)
        idx[i:i + block] = d2.argmin(1); d[i:i + block] = np.sqrt(np.maximum(d2.min(1), 0))
    return d, idx


def cost(D, V, n_boot=N_BOOT):
    """The main SIDD table: what routing costs against the fixed choice a deployment would make."""
    rows, landing = [], {}
    for arm in ARMS:
        cols = _cols(arm)
        R, lab = _syn(D, cols)
        mu, sd = R.mean(0), np.where(R.std(0) < 1e-12, 1.0, R.std(0))
        _, j = _nn((V["Z"][:, cols] - mu) / sd, (R - mu) / sd)
        retrieved = lab[j]
        landing[arm] = np.array([str(D["conds"][D["lib"][c]]) for c in retrieved])
        for tb in POOLS:
            Psyn = D["P"][tb][0][:, D["lib"]]
            perf = Psyn.mean(axis=(0, 2)); fx = int(Psyn.mean(axis=(0, 1, 2)).argmax())
            Pv = V["P"][tb]
            routed = Pv[np.arange(len(Pv)), perf.argmax(1)[retrieved]]
            hind = int(Pv.mean(0).argmax())
            M = np.stack([routed - Pv[:, fx], Pv.max(1) - routed, Pv.max(1) - Pv[:, fx],
                          Pv[:, hind] - Pv[:, fx]], 1)
            pt, dr = cluster_boot(M, V["images"], n_boot=n_boot)
            lo, hi = ci(dr)
            for i, m in enumerate(["gain vs synthetic fixed", "regret vs oracle", "headroom",
                                   "SIDD-hindsight fixed vs synthetic fixed"]):
                rows.append(dict(arm=arm, pool=tb, pool_label=L.POOL_LABEL[tb], metric=m,
                                 value=float(pt[i]), lo=float(lo[i]), hi=float(hi[i]),
                                 synthetic_fixed=D["P"][tb][1][fx],
                                 sidd_hindsight_fixed=D["P"][tb][1][hind],
                                 specialists=V["specialists"], n_blocks=len(Pv),
                                 n_images=int(len(set(V["images"])))))
    land = pd.DataFrame({a: pd.Series(landing[a]).value_counts() for a in ARMS}).fillna(0).astype(int)
    return pd.DataFrame(rows), land.reset_index().rename(columns={"index": "retrieved_condition"})


def covering(D, V, Sm, n_boot=N_BOOT):
    """Add real references to the library and see how much of the hole they cover."""
    if Sm is None:
        return None
    LIBS = ["synthetic", "synthetic + SIDD Small", "SIDD Small only"]
    rows = []
    for arm in ARMS:
        cols = _cols(arm)
        G = {}
        for kind in LIBS:
            parts_R, parts_lab, perf = [], [], {tb: {} for tb in POOLS}
            if kind != "SIDD Small only":
                R, lab = _syn(D, cols)
                parts_R.append(R)
                parts_lab.append(np.array([str(D["conds"][D["lib"][c]]) for c in lab]))
                for tb in POOLS:
                    pf = D["P"][tb][0][:, D["lib"]].mean(axis=(0, 2))
                    for i, c in enumerate(D["lib"]):
                        perf[tb][str(D["conds"][c])] = pf[i]
            if kind != "synthetic":
                parts_R.append(Sm["Z"][:, cols])
                parts_lab.append(np.array(["SIDD " + b for b in Sm["band"]]))
                for tb in POOLS:
                    for b in np.unique(Sm["band"]):
                        perf[tb]["SIDD " + b] = Sm["P"][tb][Sm["band"] == b].mean(0)
            R = np.concatenate(parts_R); lab = np.concatenate(parts_lab)
            mu, sd = R.mean(0), np.where(R.std(0) < 1e-12, 1.0, R.std(0))
            d1, j = _nn((V["Z"][:, cols] - mu) / sd, (R - mu) / sd)
            for tb in POOLS:
                Psyn = D["P"][tb][0][:, D["lib"]]
                fx = int(Psyn.mean(axis=(0, 1, 2)).argmax())
                ch = np.array([perf[tb][l].argmax() for l in lab[j]])
                Pv = V["P"][tb]
                routed = Pv[np.arange(len(Pv)), ch]
                G[(kind, tb)] = np.stack([routed - Pv[:, fx], Pv.max(1) - routed], 1)
            if kind == "synthetic + SIDD Small":
                real = float(np.mean([str(x).startswith("SIDD") for x in lab[j]]))
        for tb in POOLS:
            M = np.concatenate([G[(k, tb)] for k in LIBS], 1)
            pt, dr = cluster_boot(M, V["images"], n_boot=n_boot)
            lo, hi = ci(dr)
            for i, k in enumerate(LIBS):
                rows.append(dict(arm=arm, pool=tb, pool_label=L.POOL_LABEL[tb], library=k,
                                 gain=float(pt[2 * i]), gain_lo=float(lo[2 * i]),
                                 gain_hi=float(hi[2 * i]), regret=float(pt[2 * i + 1]),
                                 regret_lo=float(lo[2 * i + 1]), regret_hi=float(hi[2 * i + 1]),
                                 share_retrieving_a_real_reference=real,
                                 specialists_validation=V["specialists"],
                                 specialists_small_metrics=Sm["specialists_metrics"],
                                 status=("final"
                                         if (tb != "specialists_14"
                                             or Sm["specialists_metrics"] == "v2")
                                         else "v1 SIDD Small metrics - not for quotation")))
    return pd.DataFrame(rows)


def envelope(D, V):
    """How far outside the library's own range each coordinate of a SIDD block sits."""
    R, _ = _syn(D, list(range(len(NAMES13))))
    mu, sd = R.mean(0), np.where(R.std(0) < 1e-12, 1.0, R.std(0))
    Rs = (R - mu) / sd; Q = (V["Z"] - mu) / sd
    lib = np.percentile(Rs, [1, 99], axis=0); q = np.percentile(Q, [25, 50, 75], axis=0)
    return pd.DataFrame(dict(coordinate=NAMES13, library_p1=lib[0], library_p99=lib[1],
                             sidd_p25=q[0], sidd_median=q[1], sidd_p75=q[2],
                             share_outside=((Q < lib[0]) | (Q > lib[1])).mean(0)))
