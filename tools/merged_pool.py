"""One pool instead of four: route over the union of every candidate in the paper.

    python tools/merged_pool.py            # from the bundle root or from tools/

POST-FREEZE ANALYSIS, declared as such. Written on 6 November 2026 after the ICLR 2027 reviews, at
the supervisor's request (merge the classical, specialist and general-purpose pools). Nothing in the
frozen protocol changes: same tensors, same leave-one-domain-out folds (loaders.fold), same 1-NN
rule on D13, same calibration-fixed baseline rule, same cell mean, same paired bootstrap
(stats.boot, 5000 replicates, seed 20260915). Specialists are the v2 (DIV2K-trained) ones.

THE UNION. The four published pools share columns: the hybrid pool re-uses five classical
filters and eight general-purpose networks, and the general-purpose pool's `S_SwinIR` is the
hybrid pool's `S_SwinIR_s15`. Every shared column is checked to be bit-identical before it is
dropped, which leaves 36 distinct candidates:

    classical         the 10 classical filters + adaptive_median_w7 (from the hybrid pool)
    specialists       the 14 v2 specialists
    general-purpose   the 8 general-purpose networks + S_SwinIR_s25, S_SwinIR_s50, S_NAFNet_SIDD_w32

`wavelet` stays excluded (loaders.EXCLUDED_CANDIDATES). Column order is classical, specialists,
general-purpose, each in its published order; it only matters for argmax ties.

POOLS, fixed before the first run:

    union_36                 all 36
    union without classical  the 25 networks
    union without specialists
    union without general-purpose

The four published pools are recomputed beside them as the reference.

QUANTITIES, per pool:

    fixed / routed / oracle   mean PSNR on the 26 held-out conditions (cell mean)
    gain, oracle_gap, recovered
                              as in the paper (routing gain over calibration-fixed)
    routed_vs_union           paired difference in routed PSNR against union_36, with its interval:
                              does routing over everything beat routing within each pool?
    oracle_vs_union           the same for the oracle (what the larger pool could give)
    decision_class            share of images whose 1-NN, over all 40 conditions of the other nine
                              domains, has the same best candidate
    chosen_<family>           for the merged pools, the share of routed choices in each family

Per condition family (loaders.family_of) the routed PSNR and the family of the chosen candidate
are written to csv/merged_pool_family.csv.

Writes csv/merged_pool.csv and csv/merged_pool_family.csv (with the matching tables/*.tex).
"""
from __future__ import annotations

import os, sys, time
import numpy as np
import pandas as pd

FINAL = os.path.abspath("..") if os.path.isdir(os.path.join("..", "lib")) else os.getcwd()
os.chdir(FINAL); sys.path.insert(0, os.path.join(FINAL, "lib"))

import loaders as L
import stats as S
import geometry as G

PUBLISHED = ("classical_11", "specialists_14", "sota_8", "mixed_best_18")
PUBLISHED_GAIN = {"classical_11": 1.3634517756881428, "specialists_14": 1.5772829581195444,
                  "sota_8": 0.14239858933676872, "mixed_best_18": 0.9857558722818381}
#: Hybrid columns that are another pool's column under a different name.
ALIASES = {"S_SwinIR_s15": "S_SwinIR"}
FAMILIES = ("classical", "specialists", "general-purpose")
N_UNION = 36

t0 = time.time()
def log(m): print(f"[{time.time() - t0:6.1f}s] {m}", flush=True)


def family_of_candidate(name: str) -> str:
    if name.startswith("M_"): return "specialists"
    if name.startswith("S_"): return "general-purpose"
    return "classical"


def build_union(D):
    """(P (dom, cond, img, 36), names). Every dropped duplicate is checked bit-identical."""
    cols, names = [], []
    for tb in ("classical_11", "specialists_14", "sota_8", "mixed_best_18"):
        P, nm = D["P"][tb]
        for j, n in enumerate(nm):
            canon = ALIASES.get(n, n)
            if canon in names:
                if not np.array_equal(cols[names.index(canon)], P[..., j]):
                    raise RuntimeError(f"{tb}:{n} differs from the column already named {canon}")
                continue
            cols.append(P[..., j]); names.append(canon)
    order = sorted(range(len(names)), key=lambda i: FAMILIES.index(family_of_candidate(names[i])))
    Pu = np.stack([cols[i] for i in order], -1); names = [names[i] for i in order]
    if Pu.shape[-1] != N_UNION:
        raise RuntimeError(f"union has {Pu.shape[-1]} candidates, expected {N_UNION}")
    if len(set(names)) != len(names):
        raise RuntimeError("duplicate names in the union")
    for a in range(Pu.shape[-1]):
        for b in range(a):
            if np.array_equal(Pu[..., a], Pu[..., b]):
                raise RuntimeError(f"{names[a]} and {names[b]} are the same column")
    return Pu, names


def routed_choices(D, tb):
    """(n_dom, n_img, n_cond) index of the routed candidate."""
    nd, ni, nc = D["Z"].shape[0], D["Z"].shape[2], len(D["novel"])
    out = np.empty((nd, nc, ni), int)
    for td in range(nd):
        out[td] = L.fold(D, tb, td)["hard"].reshape(nc, ni)
    return out.transpose(0, 2, 1)


def main():
    D = L.load_discrete()
    Pu, un = build_union(D)
    fam_c = np.array([family_of_candidate(n) for n in un])
    log(f"union: {len(un)} candidates, " + ", ".join(f"{f} {int((fam_c == f).sum())}" for f in FAMILIES))

    pools = {tb: D["P"][tb] for tb in PUBLISHED}
    pools["union_36"] = (Pu, un)
    for f in FAMILIES:
        keep = np.where(fam_c != f)[0]
        pools[f"union without {f}"] = (Pu[..., keep], [un[i] for i in keep])
    DD = dict(D, P=pools)
    order = ["union_36", *(f"union without {f}" for f in FAMILIES), *PUBLISHED]
    label = {**L.POOL_LABEL, "union_36": "Union (36)",
             **{f"union without {f}": f"Union without {f}" for f in FAMILIES}}

    novel_conds = [D["conds"][i] for i in D["novel"]]
    cfam = np.asarray(L.family_of(novel_conds))
    retrieved, _ = G._retrieve(D)                                     # descriptor-only, pool-free

    arms, meta = [], {}
    for tb in order:
        fixed, routed, oracle = L.routing_psnr(DD, tb)
        P, nm = pools[tb]
        fx = {L.fold(DD, tb, td)["fixed_name"] for td in range(P.shape[0])}
        ch = routed_choices(DD, tb)
        meta[tb] = dict(fixed_names=" ".join(sorted(fx)), choices=ch, names=nm)
        arms += [fixed, routed, oracle]
    A = np.stack(arms, -1)                                            # (dom, img, cond, 3 * pools)
    point, draws = S.boot(A)
    pool_ix = {tb: 3 * i for i, tb in enumerate(order)}
    u = pool_ix["union_36"]

    rows = []
    for tb in order:
        i = pool_ix[tb]; P, nm = pools[tb]; nd = P.shape[0]
        gain_d = draws[:, i + 1] - draws[:, i]; glo, ghi = S.ci(gain_d)
        gap = point[i + 2] - point[i]
        rvu = draws[:, i + 1] - draws[:, u + 1]; rlo, rhi = S.ci(rvu)
        ovu = draws[:, i + 2] - draws[:, u + 2]; olo, ohi = S.ci(ovu)
        if tb in PUBLISHED_GAIN and abs((point[i + 1] - point[i]) - PUBLISHED_GAIN[tb]) > 1e-9:
            raise RuntimeError(f"{tb}: gain {point[i + 1] - point[i]:.6f}, "
                               f"published {PUBLISHED_GAIN[tb]:.6f}")
        pref = np.stack([P[[d for d in range(nd) if d != td]].mean(axis=(0, 2)).argmax(1)
                         for td in range(nd)])
        same = np.stack([pref[td][retrieved[td]] == pref[td][:, None] for td in range(nd)])
        ch = meta[tb]["choices"]; fam_nm = np.array([family_of_candidate(n) for n in nm])
        row = dict(pool=tb, pool_label=label[tb], n_candidates=len(nm),
                   fixed_candidate=meta[tb]["fixed_names"],
                   fixed=float(point[i]), routed=float(point[i + 1]), oracle=float(point[i + 2]),
                   gain=float(point[i + 1] - point[i]), lo=glo, hi=ghi,
                   oracle_gap=float(gap), recovered=float((point[i + 1] - point[i]) / gap),
                   routed_vs_union=float(point[i + 1] - point[u + 1]),
                   routed_vs_union_lo=rlo, routed_vs_union_hi=rhi,
                   routed_vs_union_sig=(tb != "union_36") and not (rlo <= 0 <= rhi),
                   oracle_vs_union=float(point[i + 2] - point[u + 2]),
                   oracle_vs_union_lo=olo, oracle_vs_union_hi=ohi,
                   decision_class=float(same.mean()))
        for f in FAMILIES:
            row[f"chosen_{f}"] = float((fam_nm[ch] == f).mean())
        rows.append(row)
        log(f"{label[tb]:34s} K={len(nm):2d}  fixed {point[i]:.3f}  routed {point[i + 1]:.3f}  "
            f"oracle {point[i + 2]:.3f}  gain {point[i + 1] - point[i]:+.3f}  "
            f"routed-union {point[i + 1] - point[u + 1]:+.3f} [{rlo:+.3f}, {rhi:+.3f}]")

    fam_rows = []
    for f in sorted(set(cfam)):
        m = cfam == f
        pf = A[:, :, m].mean(axis=(0, 1, 2))
        for tb in order:
            i = pool_ix[tb]; nm = pools[tb][1]
            fam_nm = np.array([family_of_candidate(n) for n in nm])
            ch = meta[tb]["choices"][:, :, m]
            r = dict(pool=tb, pool_label=label[tb], condition_family=f, n_conditions=int(m.sum()),
                     fixed=float(pf[i]), routed=float(pf[i + 1]), oracle=float(pf[i + 2]),
                     gain=float(pf[i + 1] - pf[i]), routed_vs_union=float(pf[i + 1] - pf[u + 1]))
            for g in FAMILIES:
                r[f"chosen_{g}"] = float((fam_nm[ch] == g).mean())
            fam_rows.append(r)

    S.write(pd.DataFrame(rows), "merged_pool")
    S.write(pd.DataFrame(fam_rows), "merged_pool_family")
    log("wrote csv/merged_pool.csv and csv/merged_pool_family.csv")


if __name__ == "__main__":
    main()
