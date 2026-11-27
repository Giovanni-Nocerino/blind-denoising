"""Liu's supervised noise-type classifier against a like-for-like Z13 type router.

The comparison is deliberately narrow. Liu's output space has four classes - Gaussian, Poisson,
Speckle, S&P - so the only honest comparator is our descriptor restricted to those same four
classes, dispatching the same way. Our full 14-condition router is a different object and does not
appear here.

    calibration   the eight library conditions that fall inside the taxonomy
    primary       the four held-out conditions of the same families at unseen levels
    secondary     the four mixtures Liu's taxonomy can name at all, as a stress test
    outside       the remaining eighteen held-out conditions, where the taxonomy has nothing to say

Both arms dispatch a TYPE to the candidate that is best on that type's calibration conditions,
fitted on the nine training domains of the fold. One denoiser call each. The CNN's probabilities
are read from the frozen arm files; nothing is retrained here.

Two departures from the frozen Liu tables, both declared:
  * the specialists pool is v2 (DIV2K), as everywhere else in the paper; the frozen tables were
    computed against v1, so the Specialists column moves and the other three do not;
  * the intervals come from FINAL's bootstrap. It is the same estimator with the same seed, so the
    numbers should agree to the last digit - and the notebook checks that they do.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

import loaders as L
import stats as S

TYPE_NAMES = ("Gaussian", "Poisson", "Speckle", "S&P")
TYPE_CONDITIONS = {"Gaussian": ("gaussian_15", "gaussian_25", "gaussian_50"),
                   "Poisson": ("poisson_30", "poisson_10"),
                   "Speckle": ("speckle_10", "speckle_20"),
                   "S&P": ("sp_5pct",)}
SINGLE_QUERIES = ("gaussian_35", "poisson_20", "speckle_15", "sp_8pct")
LIU_MIXTURES = ("G25+P30_p03", "G25+P30_p06", "G25+SP5_p03", "G25+SP5_p06")

ARM_LABEL = {"resize_b1": "resize 1x (faithful)", "resize_b9_s2508": "resize 9x, matched steps",
             "resize_b9_s7752": "resize 9x, 7752 steps", "crop_b1": "crop 1x",
             "crop_b9_s2508": "crop 9x, matched steps", "crop_b9_s7752": "crop 9x, 7752 steps",
             "resize_bicubic_b1": "bicubic 1x"}


def type_of(condition: str):
    """Explicit order: `sp_` must never be confused with `speckle`."""
    c = str(condition)
    if c.startswith("gaussian"): return "Gaussian"
    if c.startswith("poisson"): return "Poisson"
    if c.startswith("speckle"): return "Speckle"
    if c.startswith("sp_"): return "S&P"
    return None


def taxonomy(D):
    """Indices of the eight calibration conditions, their type labels, and the query subsets."""
    conds = [str(c) for c in D["conds"]]
    lib8 = [conds.index(c) for t in TYPE_NAMES for c in TYPE_CONDITIONS[t]]
    labels8 = np.array([TYPE_NAMES.index(type_of(conds[i])) for i in lib8])
    if [conds[i] for i in lib8] != [c for t in TYPE_NAMES for c in TYPE_CONDITIONS[t]]:
        raise RuntimeError("the calibration conditions are not in the declared order")
    novel = [conds[i] for i in D["novel"]]
    pos = {c: i for i, c in enumerate(novel)}
    subsets = {"primary (4 unseen levels)": [pos[c] for c in SINGLE_QUERIES],
               "mixtures Liu can name": [pos[c] for c in LIU_MIXTURES]}
    inside = subsets["primary (4 unseen levels)"] + subsets["mixtures Liu can name"]
    subsets["outside the taxonomy"] = [i for i in range(len(novel)) if i not in inside]
    subsets["all 26 held-out"] = list(range(len(novel)))
    return lib8, labels8, subsets, novel


def type_router(D, lib8):
    """Nearest of the eight in-taxonomy calibration references -> its type. -> (10, 26, 30)."""
    Z = D["Z"]
    out = np.empty((Z.shape[0], len(D["novel"]), Z.shape[2]), int)
    for td in range(Z.shape[0]):
        tr = [d for d in range(Z.shape[0]) if d != td]
        R = Z[tr][:, lib8].transpose(1, 0, 2, 3).reshape(-1, Z.shape[-1])
        rc = np.repeat(np.asarray(lib8), len(tr) * Z.shape[2])
        mu, sd = R.mean(0), R.std(0); sd = np.where(sd < 1e-9, 1.0, sd)
        Rs = (R - mu) / sd
        Q = (Z[td, D["novel"]].reshape(-1, Z.shape[-1]) - mu) / sd
        d2 = (Q ** 2).sum(1)[:, None] + (Rs ** 2).sum(1)[None] - 2 * Q @ Rs.T
        sel = rc[d2.argmin(1)].reshape(len(D["novel"]), Z.shape[2])
        out[td] = np.vectorize(lambda c: TYPE_NAMES.index(type_of(D["conds"][int(c)])))(sel)
    return out


def load_arm(name):
    """One frozen CNN arm: type probabilities (10, 26, 30, 4) and its declared budget."""
    p = os.path.join(L.RAW, "liu", f"liu_types_{name}.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p, allow_pickle=False)
    probs = np.asarray(z["probs"], float)
    if probs.shape != (10, 26, 30, 4):
        raise RuntimeError(f"{name}: probability tensor {probs.shape}, expected (10,26,30,4)")
    return dict(probs=probs, variant=str(z["variant"]), budget=int(z["budget"]),
                epochs=int(z["epochs"]), steps=int(z["steps"]) if "steps" in z.files else 0,
                seen_accuracy=float(np.asarray(z["acc_seen"]).mean()))


def arm_psnr(D, tb, lib8, labels8, z13_types, cnn_types=None):
    """PSNR of every arm on the 26 held-out conditions, as (10, 30, 26) - the cell layout."""
    P, _ = D["P"][tb]
    novel = D["novel"]
    names = ["z13_type", "fixed_in_taxonomy", "fixed_full_library", "oracle"]
    if cnn_types is not None:
        names.insert(0, "liu_cnn")
    out = {n: np.zeros((10, 30, len(novel))) for n in names}
    for td in range(10):
        tr = [d for d in range(10) if d != td]
        type_perf = np.stack([P[tr][:, [lib8[i] for i in np.flatnonzero(labels8 == t)]]
                              .mean(axis=(0, 1, 2)) for t in range(4)])
        best_type = type_perf.argmax(1)
        fixed = int(type_perf.mean(0).argmax())
        fixed_full = int(P[tr][:, D["lib"]].mean(axis=(0, 1, 2)).argmax())
        block = P[td][novel]                                        # (26, 30, K)
        out["z13_type"][td] = np.take_along_axis(
            block, best_type[z13_types[td]][..., None], -1)[..., 0].T
        if cnn_types is not None:
            out["liu_cnn"][td] = np.take_along_axis(
                block, best_type[cnn_types[td]][..., None], -1)[..., 0].T
        out["fixed_in_taxonomy"][td] = block[..., fixed].T
        out["fixed_full_library"][td] = block[..., fixed_full].T
        out["oracle"][td] = block.max(-1).T
    return out


def routing_table(D, arms=None, n_boot=S.N_BOOT):
    """CNN minus Z13 type router, per arm, per pool, per query subset - our bootstrap."""
    lib8, labels8, subsets, novel = taxonomy(D)
    z13_types = type_router(D, lib8)
    arms = arms or list(ARM_LABEL)
    rows = []
    for a in arms:
        got = load_arm(a)
        if got is None:
            rows.append(dict(arm=a, status="missing")); continue
        cnn_types = got["probs"].argmax(-1)
        for tb in D["toolboxes"]:
            AP = arm_psnr(D, tb, lib8, labels8, z13_types, cnn_types)
            for sub, pos in subsets.items():
                V = np.stack([AP[k][:, :, pos] for k in
                              ("liu_cnn", "z13_type", "fixed_in_taxonomy", "oracle")], -1)
                base = V[..., [2]]
                point, draws = S.boot(V - base, n_boot=n_boot)
                d = draws[:, 0] - draws[:, 1]
                lo, hi = S.ci(d)
                rows.append(dict(arm=a, arm_label=ARM_LABEL.get(a, a), variant=got["variant"],
                                 budget=got["budget"], steps=got["steps"],
                                 seen_type_accuracy=got["seen_accuracy"], pool=tb,
                                 pool_label=L.POOL_LABEL[tb], subset=sub, n_conditions=len(pos),
                                 cnn_gain=float(point[0]), z13_gain=float(point[1]),
                                 headroom=float(point[3]), cnn_minus_z13=float(point[0] - point[1]),
                                 lo=lo, hi=hi, significant=not (lo <= 0 <= hi), status="ok"))
    return pd.DataFrame(rows)


def type_accuracy(D, arms=None):
    """Type accuracy on the four unseen levels: the CNN against the descriptor, per class."""
    lib8, labels8, subsets, novel = taxonomy(D)
    z13_types = type_router(D, lib8)
    pos = subsets["primary (4 unseen levels)"]
    truth = np.array([TYPE_NAMES.index(type_of(novel[p])) for p in pos])
    rows = []
    for p, c in zip(pos, [novel[p] for p in pos]):
        t = TYPE_NAMES.index(type_of(c))
        rows.append(dict(arm="z13_type_router", arm_label="Z13 type router", condition=c,
                         true_type=TYPE_NAMES[t], accuracy=float((z13_types[:, p, :] == t).mean())))
    rows.append(dict(arm="z13_type_router", arm_label="Z13 type router", condition="all four",
                     true_type="", accuracy=float(np.mean(
                         [(z13_types[:, p, :] == t).mean() for p, t in zip(pos, truth)]))))
    for a in (arms or list(ARM_LABEL)):
        got = load_arm(a)
        if got is None:
            continue
        ct = got["probs"].argmax(-1)
        accs = []
        for p, t, c in zip(pos, truth, [novel[p] for p in pos]):
            acc = float((ct[:, p, :] == t).mean()); accs.append(acc)
            rows.append(dict(arm=a, arm_label=ARM_LABEL.get(a, a), condition=c,
                             true_type=TYPE_NAMES[t], accuracy=acc,
                             seen_type_accuracy=got["seen_accuracy"]))
        rows.append(dict(arm=a, arm_label=ARM_LABEL.get(a, a), condition="all four", true_type="",
                         accuracy=float(np.mean(accs)), seen_type_accuracy=got["seen_accuracy"]))
    return pd.DataFrame(rows)
