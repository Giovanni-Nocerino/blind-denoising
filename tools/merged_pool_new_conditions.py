"""The merged pool on the held-out JPEG and Poisson-Gaussian conditions.

    python tools/merged_pool_new_conditions.py

POST-FREEZE ANALYSIS, declared as such. Written on 7 November 2026. It applies the union of
tools/merged_pool.py (36 distinct candidates, the same deduplication and column order) to the cells
of tools/jpeg_conditions.py and tools/poisson_gaussian_conditions.py, once all four pools have been
scored on them (classical: CPU; specialists: tools/specialists_new_conditions.py; General-purpose and
Hybrid: tools/general_new_conditions.py). Routing is exactly that of jpeg_conditions.analyze:
leave-one-domain-out references, z-score, condition -> candidate table and calibration-fixed
candidate from loaders.fold, 1-NN on D13.

GATE: the routing gain of each published pool, pooled over the suite's conditions, must equal the
"all <n>" row of the CSV that jpeg_conditions.analyze wrote for that pool, to 1e-9.

Per suite and pool: fixed / routed / oracle, the routing gain with its interval, the paired
difference in routed PSNR against the union (routed_vs_union) and the share of routed choices in
each candidate family. Statistics: cell mean, stats.boot (5000 draws, seed 20260915).

Writes csv/merged_pool_new_conditions.csv with tables/merged_pool_new_conditions.tex.
"""
from __future__ import annotations

import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jpeg_conditions as J                                    # sets the working directory and paths
import specialists_new_conditions as SN
import general_new_conditions as GN
import merged_pool as MP

import loaders as L
import stats as S
import d13_final

PUBLISHED = ("classical_11", "specialists_14", "sota_8", "mixed_best_18")
CSV_OF = {"classical_11": "{base}", "specialists_14": "{base}_specialists",
          "sota_8": "{base}_general", "mixed_best_18": "{base}_hybrid"}
BASE = {"jpeg": "jpeg_conditions", "pg": "poisson_gaussian_conditions"}


def pool_tensors(D, key):
    """{pool: P (dom, cond, img, K)} on the new cells, columns in the frozen pool order."""
    s = SN.SUITES[key]
    files = {"classical_11": s["gen"], "specialists_14": s["out"],
             "sota_8": GN.POOL_OUT[(key, "sota_8")], "mixed_best_18": GN.POOL_OUT[(key, "mixed_best_18")]}
    out = {}
    for tb, f in files.items():
        z = np.load(f, allow_pickle=True)
        if [str(x) for x in z["conditions"]] != list(s["names"]) or [str(x) for x in z["domains"]] != list(D["domains"]):
            raise RuntimeError(f"{f} is indexed differently from the declared conditions")
        keep, kept = L._keep_columns([str(x) for x in z["names"]])
        if kept != list(D["P"][tb][1]):
            raise RuntimeError(f"{f}: candidates differ from the frozen {tb} pool")
        out[tb] = np.asarray(z["P"], float)[..., keep]
    return out


def union_new(D, Pn, union_names):
    """The 36 union columns on the new cells, each taken from the first published pool holding it,
    and checked equal wherever two pools hold it."""
    cols = {}
    for tb in PUBLISHED:
        for j, n in enumerate(D["P"][tb][1]):
            c = MP.ALIASES.get(n, n)
            if c in cols:
                if not np.array_equal(cols[c], Pn[tb][..., j]):
                    raise RuntimeError(f"{tb}:{n} differs on the new cells from the column already named {c}")
                continue
            cols[c] = Pn[tb][..., j]
    return np.stack([cols[n] for n in union_names], -1)


def route(D, tb, Zq, Pq):
    """(fixed, routed, oracle, choice) on the new cells, as jpeg_conditions.analyze computes them."""
    nd, nc, ni = Pq.shape[:3]
    fixed = np.empty((nd, nc, ni)); routed = np.empty_like(fixed); ch = np.empty((nd, nc, ni), int)
    names = set()
    for td in range(nd):
        f = L.fold(D, tb, td)
        Q = (Zq[td].reshape(-1, Zq.shape[-1]) - f["mu"]) / f["sd"]
        nc_ = f["ref_cond"][((Q[:, None] - f["refs"][None]) ** 2).sum(-1).argmin(1)]
        ch[td] = f["best_for_lib"][nc_].reshape(nc, ni)
        fixed[td] = Pq[td][..., f["fixed"]]
        routed[td] = np.take_along_axis(Pq[td], ch[td][..., None], -1)[..., 0]
        names.add(f["fixed_name"])
    return fixed, routed, Pq.max(-1), ch, " ".join(sorted(names))


def main():
    D = L.load_discrete()
    Pu, un = MP.build_union(D)
    rows = []
    for key in ("jpeg", "pg"):
        s = SN.SUITES[key]
        Pn = pool_tensors(D, key)
        pools = {tb: (D["P"][tb][0], list(D["P"][tb][1])) for tb in PUBLISHED}
        pools["union_36"] = (Pu, un)
        Pn["union_36"] = union_new(D, Pn, un)
        DD = dict(D, P=pools)
        Zq = d13_final.z13_from_z17(np.asarray(np.load(s["gen"])["Z17"], float), D["scale"])
        order = ["union_36", *PUBLISHED]
        arms, meta = [], {}
        for tb in order:
            fixed, routed, oracle, ch, fx = route(DD, tb, Zq, Pn[tb])
            arms += [fixed, routed, oracle]; meta[tb] = (ch, fx)
        A = np.stack([a.transpose(0, 2, 1) for a in arms], -1)               # (dom, img, cond, arms)
        pt, dr = S.boot(A)
        u = 0
        for i, tb in enumerate(order):
            k = 3 * i
            gain = pt[k + 1] - pt[k]
            if tb in PUBLISHED:
                ref = pd.read_csv(os.path.join(J.FINAL, "csv", CSV_OF[tb].format(base=BASE[key]) + ".csv"))
                pub = float(ref.loc[ref.condition.str.startswith("all"), "gain"].iloc[0])
                if abs(gain - pub) > 1e-9:
                    raise RuntimeError(f"{key} {tb}: gain {gain:.6f}, published {pub:.6f}")
            glo, ghi = S.ci(dr[:, k + 1] - dr[:, k])
            rlo, rhi = S.ci(dr[:, k + 1] - dr[:, u + 1])
            ch, fx = meta[tb]
            nm = Pn[tb].shape[-1]
            names = un if tb == "union_36" else list(D["P"][tb][1])
            fam = np.array([MP.family_of_candidate(n) for n in names])
            row = dict(suite="JPEG" if key == "jpeg" else "Poisson-Gaussian", pool=tb,
                       pool_label="Union (36)" if tb == "union_36" else L.POOL_LABEL[tb], n_candidates=nm,
                       fixed_candidate=fx, fixed=float(pt[k]), routed=float(pt[k + 1]), oracle=float(pt[k + 2]),
                       gain=float(gain), lo=glo, hi=ghi, oracle_gap=float(pt[k + 2] - pt[k]),
                       routed_vs_union=float(pt[k + 1] - pt[u + 1]), routed_vs_union_lo=rlo,
                       routed_vs_union_hi=rhi)
            for f in MP.FAMILIES:
                row[f"chosen_{f}"] = float((fam[ch] == f).mean())
            rows.append(row)
            J.log(f"{key:4s} {row['pool_label']:16s} K={nm:2d} fixed {pt[k]:.2f} routed {pt[k + 1]:.2f} "
                  f"oracle {pt[k + 2]:.2f} gain {gain:+.3f} [{glo:+.3f}, {ghi:+.3f}] vs union "
                  f"{row['routed_vs_union']:+.3f} [{rlo:+.3f}, {rhi:+.3f}]  "
                  + " ".join(f"{f[:4]} {row['chosen_' + f]:.2f}" for f in MP.FAMILIES))
    S.write(pd.DataFrame(rows), "merged_pool_new_conditions")
    J.log("wrote csv/merged_pool_new_conditions.csv")


if __name__ == "__main__":
    main()
