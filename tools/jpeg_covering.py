"""Covering the JPEG hole with JPEG references, as the paper covers the SIDD hole with SIDD Small.

    python tools/jpeg_covering.py

POST-FREEZE ANALYSIS, declared as such. Written on 7 November 2026, after the v2 specialists lost
1.05 dB to their calibration-fixed candidate on the nine JPEG conditions of tools/jpeg_conditions.py
(csv/jpeg_conditions_specialists.csv). It mirrors lib/sidd.py `covering` and
tools/sidd_cover_heldout.py: labelled references of the new corruption are appended to the
synthetic bank, each new label maps to the candidate with the best mean PSNR on its references,
and the router is otherwise unchanged (Z13, z-scored on the joint bank, 1-NN). No image is
generated and no candidate is added: the cells, descriptors and PSNR are those already written by
tools/jpeg_conditions.py (classical pool) and tools/specialists_new_conditions.py (v2 specialists).

Everything is leave-one-domain-out, as loaders.fold: the synthetic references, the JPEG references
and every table entry come from the nine training domains; the held-out domain contributes only
queries. Queries are the held-out domain's JPEG cells.

LABELS of the JPEG references, the choice this analysis turns on:

    quality      "JPEG q<Q>": the encoder quality, which a JPEG file carries in its quantisation
                 tables. The analogue of the ISO band that labels SIDD Small: metadata a user has.
                 Each label pools the covered bases, so it cannot tell gaussian_15 from gaussian_25.
    condition    "<base>+jpeg<Q>": also the noise before compression, which no user knows. An
                 upper bound, reported as such.

PROTOCOLS, from the easiest to the one that matters:

    all covered          the nine conditions are references; the nine are queried
    quality out          references from the other two qualities; the third is queried
    base out             references from the other two base noises; the third is queried. The
                         analogue of the SIDD camera-out control: is gaussian_25 + JPEG fixed by
                         covering gaussian_15 and poisson_30 under JPEG?

BASELINES: the synthetic calibration-fixed candidate (tv_0.15, M_laplacian_25), as everywhere else,
and the single best candidate on the covered JPEG references (training domains), which is what a
user who collected those references would otherwise deploy on JPEG input.

CONTROL: appending references can capture queries of the frozen benchmark. The 26 held-out
conditions are routed again with the largest bank (all nine covered) and their gain is compared,
paired, with the published one, which the synthetic arm must reproduce to 1e-9.

Statistics: cell mean, paired bootstrap over domains x photographs (lib/stats.boot), 5000 draws,
seed 20260915.

Writes csv/jpeg_covering.csv and csv/jpeg_covering_control.csv, with the matching tables/*.tex.
"""
from __future__ import annotations

import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jpeg_conditions as J                                    # sets the working directory and paths
import specialists_new_conditions as SN

import loaders as L
import stats as S
import d13_final

POOLS = {"classical_11": None, "specialists_14": SN.SUITES["jpeg"]["out"]}
PUBLISHED_GAIN = {"classical_11": 1.3634517756881428, "specialists_14": 1.5772829581195444}
#: The "all 9" gain of the synthetic bank in csv/jpeg_conditions*.csv; the synthetic arm must match.
PUBLISHED_JPEG = {"classical_11": 1.7932583152097763, "specialists_14": -1.0515006441819708}
LABELINGS = ("quality", "condition")
NAMES, CONDS = J.NAMES, J.CONDITIONS
NC = len(NAMES)


def protocols():
    """(protocol, list of (query conditions, covered conditions))."""
    allk = list(range(NC))
    yield "all covered", [(allk, allk)]
    yield "quality out", [([k for k in allk if CONDS[k][1] == q], [k for k in allk if CONDS[k][1] != q])
                          for q in J.QUALITIES]
    yield "base out", [([k for k in allk if CONDS[k][0] == b], [k for k in allk if CONDS[k][0] != b])
                       for b in J.BASES]


def is_jpeg(label):
    return str(label).startswith("JPEG") or "+jpeg" in str(label)


def label_of(k, labeling):
    return f"JPEG q{CONDS[k][1]}" if labeling == "quality" else NAMES[k]


def load_pool(D, pool):
    z = np.load(J.OUT, allow_pickle=True)
    zp = z if POOLS[pool] is None else np.load(POOLS[pool], allow_pickle=True)
    for t in (z, zp):
        if [str(x) for x in t["domains"]] != list(D["domains"]) or [str(x) for x in t["conditions"]] != NAMES:
            raise RuntimeError("a JPEG tensor is indexed differently from the declared conditions")
    keep, kept = L._keep_columns([str(x) for x in zp["names"]])
    if kept != list(D["P"][pool][1]):
        raise RuntimeError(f"the scored candidates differ from the frozen {pool} pool")
    return (np.asarray(zp["P"], float)[..., keep],
            d13_final.z13_from_z17(np.asarray(z["Z17"], float), D["scale"]))


def route(Q, R, lab, table):
    """1-NN of raw descriptors Q in bank R (z-scored on R); returns (chosen column, retrieved label)."""
    mu, sd = R.mean(0), R.std(0)
    sd = np.where(sd == 0, 1.0, sd)
    Qs, Rs = (Q - mu) / sd, (R - mu) / sd
    j = np.empty(len(Qs), int)
    for i in range(0, len(Qs), 256):
        j[i:i + 256] = ((Qs[i:i + 256, None] - Rs[None]) ** 2).sum(-1).argmin(1)
    got = lab[j]
    return np.array([table[l] for l in got]), got


def bank(D, pool, td, Pj, Zj, covered, labeling):
    """Synthetic references of the training domains plus the covered JPEG cells, raw descriptors,
    labels and the label -> candidate table, all from the training domains."""
    P = D["P"][pool][0]
    tr = [d for d in range(P.shape[0]) if d != td]
    A = D["Z"][tr][:, D["lib"]]                                          # (9, 14, 30, 13)
    R = [A.transpose(1, 0, 2, 3).reshape(-1, A.shape[-1])]
    lib_names = [str(D["conds"][c]) for c in D["lib"]]
    lab = [np.repeat(np.array(lib_names, dtype=object), len(tr) * A.shape[2])]
    perf = P[tr][:, D["lib"]].mean(axis=(0, 2))                          # (14, K)
    table = {n: int(perf[i].argmax()) for i, n in enumerate(lib_names)}
    if covered:
        R.append(Zj[tr][:, covered].transpose(1, 0, 2, 3).reshape(-1, Zj.shape[-1]))
        lab.append(np.repeat(np.array([label_of(k, labeling) for k in covered], dtype=object),
                             len(tr) * Zj.shape[2]))
        for l in dict.fromkeys(label_of(k, labeling) for k in covered):
            ks = [k for k in covered if label_of(k, labeling) == l]
            table[l] = int(Pj[tr][:, ks].mean(axis=(0, 1, 2)).argmax())
    return np.concatenate(R), np.concatenate(lab), table, tr


def run_pool(D, pool):
    Pj, Zj = load_pool(D, pool)
    nd, _, ni, K = Pj.shape
    names = list(D["P"][pool][1])
    rows = []
    for prot, splits in protocols():
        for labeling in (("synthetic",) if prot == "all covered" else ()) + LABELINGS:
            fixed = np.empty((nd, NC, ni)); routed = np.empty_like(fixed); oracle = np.empty_like(fixed)
            jfixed = np.empty_like(fixed); hit = np.zeros((nd, NC, ni), bool)
            jfixed_names = set()
            for qk, covered in splits:
                for td in range(nd):
                    cov = [] if labeling == "synthetic" else covered
                    R, lab, table, tr = bank(D, pool, td, Pj, Zj, cov, labeling if cov else "quality")
                    f = L.fold(D, pool, td)
                    if f["fixed_name"] != J.EXPECTED_FIXED[pool]:
                        raise RuntimeError(f"fold {td}: calibration-fixed is {f['fixed_name']}")
                    jf = int(Pj[tr][:, covered].mean(axis=(0, 1, 2)).argmax())
                    jfixed_names.add(names[jf])
                    ch, got = route(Zj[td, qk].reshape(-1, Zj.shape[-1]), R, lab, table)
                    Pq = Pj[td, qk]                                              # (q, img, K)
                    routed[td, qk] = np.take_along_axis(Pq, ch.reshape(len(qk), ni)[..., None], -1)[..., 0]
                    fixed[td, qk] = Pq[..., f["fixed"]]
                    jfixed[td, qk] = Pq[..., jf]
                    oracle[td, qk] = Pq.max(-1)
                    hit[td, qk] = np.array([is_jpeg(g) for g in got]).reshape(len(qk), ni)
            T = lambda x: x.transpose(0, 2, 1)
            A = np.stack([T(routed - fixed), T(routed - jfixed), T(oracle - routed), T(oracle - fixed)], -1)
            pt, dr = S.boot(A)
            if labeling == "synthetic" and abs(pt[0] - PUBLISHED_JPEG[pool]) > 1e-9:
                raise RuntimeError(f"{pool}: synthetic arm {pt[0]:.6f}, published {PUBLISHED_JPEG[pool]:.6f}")
            g, gl = {}, {}
            for b in J.BASES:
                ks = [k for k in range(NC) if CONDS[k][0] == b]
                g[b] = float((routed[:, ks] - fixed[:, ks]).mean())
            r = dict(pool=L.POOL_LABEL[pool], protocol=prot, labels=labeling,
                     fixed=float(fixed.mean()), routed=float(routed.mean()), oracle=float(oracle.mean()),
                     gain=float(pt[0]), lo=S.ci(dr[:, 0])[0], hi=S.ci(dr[:, 0])[1],
                     gain_vs_jpeg_fixed=float(pt[1]), jpeg_fixed_lo=S.ci(dr[:, 1])[0],
                     jpeg_fixed_hi=S.ci(dr[:, 1])[1],
                     jpeg_fixed=" / ".join(sorted(jfixed_names)) if labeling != "synthetic" else "",
                     regret=float(pt[2]), recovered=float(pt[0] / pt[3]) if pt[3] > 0 else float("nan"),
                     retrieves_jpeg_reference=float(hit.mean()),
                     **{f"gain_{b}": g[b] for b in J.BASES})
            rows.append(r)
            J.log(f"{pool:15s} {prot:12s} {labeling:10s} gain {pt[0]:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]"
                  f"  vs JPEG-fixed {pt[1]:+.3f}  regret {pt[2]:.3f}  JPEG ref {hit.mean():.2f}  "
                  + "  ".join(f"{b} {g[b]:+.2f}" for b in J.BASES))
    return rows, control(D, pool, Pj, Zj)


def control(D, pool, Pj, Zj):
    """The 26 frozen held-out conditions, routed with the synthetic bank and with all nine JPEG
    conditions covered, under both labelings."""
    P = D["P"][pool][0]
    nd, ni, nov = P.shape[0], P.shape[2], D["novel"]
    arms = ("synthetic",) + LABELINGS
    fixed = np.empty((nd, len(nov), ni)); routed = {a: np.empty_like(fixed) for a in arms}
    capt = {a: 0.0 for a in arms}
    for td in range(nd):
        f = L.fold(D, pool, td)
        Pq = P[td][nov]                                                          # (26, img, K)
        fixed[td] = Pq[..., f["fixed"]]
        Q = D["Z"][td, nov].reshape(-1, D["Z"].shape[-1])
        for a in arms:
            cov = [] if a == "synthetic" else list(range(NC))
            R, lab, table, _ = bank(D, pool, td, Pj, Zj, cov, a if cov else "quality")
            ch, got = route(Q, R, lab, table)
            if a == "synthetic":
                if not np.array_equal(ch, f["hard"]):
                    raise RuntimeError(f"{pool} fold {td}: the synthetic bank does not reproduce loaders.fold")
            routed[a][td] = np.take_along_axis(Pq, ch.reshape(len(nov), ni)[..., None], -1)[..., 0]
            capt[a] += float(np.mean([is_jpeg(x) for x in got])) / nd
    T = lambda x: x.transpose(0, 2, 1)
    A = np.stack([T(routed[a] - fixed) for a in arms], -1)
    pt, dr = S.boot(A)
    if abs(pt[0] - PUBLISHED_GAIN[pool]) > 1e-9:
        raise RuntimeError(f"{pool}: 26-condition gain {pt[0]:.6f}, published {PUBLISHED_GAIN[pool]:.6f}")
    rows = []
    for i, a in enumerate(arms):
        dlo, dhi = S.ci(dr[:, i] - dr[:, 0])
        rows.append(dict(pool=L.POOL_LABEL[pool], bank="synthetic" if a == "synthetic"
                         else f"synthetic + 9 JPEG ({a} labels)",
                         gain_26=float(pt[i]), lo=S.ci(dr[:, i])[0], hi=S.ci(dr[:, i])[1],
                         change=float(pt[i] - pt[0]), change_lo=dlo, change_hi=dhi,
                         captured_by_jpeg=capt[a]))
        J.log(f"{pool:15s} control {a:10s} gain_26 {pt[i]:+.3f}  change {pt[i] - pt[0]:+.4f} "
              f"[{dlo:+.4f}, {dhi:+.4f}]  captured {capt[a]:.3f}")
    return rows


if __name__ == "__main__":
    D = L.load_discrete()
    rows, ctrl = [], []
    for pool in POOLS:
        r, c = run_pool(D, pool)
        rows += r; ctrl += c
    S.write(pd.DataFrame(rows), "jpeg_covering")
    S.write(pd.DataFrame(ctrl), "jpeg_covering_control")
    J.log("wrote csv/jpeg_covering.csv and csv/jpeg_covering_control.csv")
