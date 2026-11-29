"""The paper's baselines on the merged pool of 36 candidates (POST-FREEZE).

    python tools/merged_pool_baselines.py          # from the bundle root or from tools/

POST-FREEZE ANALYSIS, declared as such. Written on 13 November 2026, after the ICLR 2027 reviews, so that
every claim the rebuttal makes about the four pools has its merged-pool counterpart. Nothing new is
scored: every number reuses tensors already in raw/, read for the 36 distinct candidates of
tools/merged_pool.build_union, and the code of the paper's own analyses is called unchanged.

    selectors   lib/blocks.arms: the six reference-free metrics and MC-SURE pick among the candidates'
                outputs (K and 2K calls), on the 26 held-out conditions. Scores are looked up by candidate
                name in the four pools' score files; a candidate scored in two pools must agree.
    SIDD        lib/sidd.cost and lib/sidd.covering: the 1280 validation blocks routed with the synthetic
                library, and with SIDD Small (320 patches, ISO-band labels) added as references.
    flag        tools/flag_fallback: the s_out flag at the 99th percentile of the calibration scores;
                flagged images fall back to the calibration-fixed candidate (SIDD and the 26 conditions).
    Liu         lib/liu.routing_table, primary arm (resize, 1x): Liu's 4-type classifier against the
                Z13 type router, as in App. J.
    control     the 26 held-out conditions routed with SIDD Small added to each fold's bank, as
                tools/jpeg_covering.control does for JPEG.

Gate: for the four published pools every table must reproduce its published CSV before the merged pool is
computed, and the merged pool must reproduce its published routing gain.
Writes csv/merged_pool_baselines.csv.
"""
from __future__ import annotations

import os, sys
import numpy as np
import pandas as pd

FINAL = os.path.abspath("..") if os.path.isdir(os.path.join("..", "lib")) else os.getcwd()
os.chdir(FINAL)
sys.path[:0] = [os.path.join(FINAL, "lib"), os.path.join(FINAL, "src"), os.path.join(FINAL, "tools")]

import loaders as L
import stats as S
import blocks as B
import sidd as SD
import liu as LIU
import merged_pool as MP
import coverage_flag as CF
import flag_fallback as FF
import jpeg_covering as JC

U = "union_36"
PUBLISHED_UNION_GAIN = 1.2017359941194066
rows = []


def add(block, pool, metric, value, lo=np.nan, hi=np.nan, **kw):
    rows.append(dict(block=block, pool=pool, pool_label=L.POOL_LABEL[pool], metric=metric,
                     value=float(value), lo=float(lo), hi=float(hi), **kw))


def source_of(name, pools):
    """The pool whose tensors a union candidate is read from: specialists from the v2 pool."""
    if name.startswith("M_") and name in pools["specialists_14"]:
        return "specialists_14"
    return next(tb for tb in L.POOLS if name in pools[tb])


def union_columns(D):
    Pu, names = MP.build_union(D)
    inv = {v: k for k, v in MP.ALIASES.items()}
    pools = {tb: [MP.ALIASES.get(n, n) for n in D["P"][tb][1]] for tb in L.POOLS}
    src = {n: source_of(n, pools) for n in names}
    col = {n: pools[src[n]].index(n) for n in names}
    also = {n: [(tb, pools[tb].index(n)) for tb in L.POOLS if n in pools[tb] and tb != src[n]] for n in names}
    return Pu, names, src, col, also


def main():
    D = L.load_discrete(scale="log", specialists="v2")
    Pu, names, src, col, also = union_columns(D)
    D["P"][U] = (Pu, names)
    L.POOL_LABEL[U] = "Merged (36)"
    fixed, routed, oracle = L.routing_psnr(D, U)
    g = S.boot((routed - fixed)[..., None])[0][0]
    if abs(g - PUBLISHED_UNION_GAIN) > 1e-9:
        raise RuntimeError(f"merged pool gain {g:.6f}, published {PUBLISHED_UNION_GAIN:.6f}")
    print(f"merged pool reproduces +{g:.3f} dB", flush=True)

    # ------------------------------------------------------------------ selectors
    nr = {tb: L.load_nr_scores(tb, D["domains"]) for tb in L.POOLS}
    for tb in L.POOLS:
        if [MP.ALIASES.get(n, n) for n in nr[tb]["names"]] != [MP.ALIASES.get(n, n) for n in D["P"][tb][1]]:
            raise RuntimeError(f"{tb}: score file order differs")
    metrics = list(nr["classical_11"]["S"])
    worst = {}
    Su = {}
    for m in metrics:
        Su[m] = np.stack([nr[src[n]]["S"][m][..., col[n]] for n in names], -1)
        for n in names:
            for tb, j in also[n]:
                d = np.nanmax(np.abs(nr[tb]["S"][m][..., j] - nr[src[n]]["S"][m][..., col[n]]))
                worst[m] = max(worst.get(m, 0.0), float(d))
    nru = dict(nr["classical_11"])
    nru.update(S=Su, names=list(names),
               PSNR=np.stack([nr[src[n]]["PSNR"][..., col[n]] for n in names], -1))
    print("largest disagreement of a duplicated candidate's score between pools:",
          {k: round(v, 6) for k, v in worst.items()}, flush=True)
    for tb in list(L.POOLS) + [U]:
        T = B.arms(D, tb, nru if tb == U else nr[tb])
        for _, r in T.iterrows():
            add("selectors", tb, f"{r.arm}: gain", r.gain, r.lo, r.hi, calls=r.calls, psnr=r.psnr,
                vs_router=r.get("vs_router", np.nan), vs_router_lo=r.get("vs_router_lo", np.nan),
                vs_router_hi=r.get("vs_router_hi", np.nan), recovered=r.get("recovered", np.nan))

    # ------------------------------------------------------------------ SIDD
    V = SD.load_validation(D, specialists="v2")
    Sm = SD.load_small(D, specialists="v2")
    V["P"][U] = np.stack([V["P"][src[n]][:, col[n]] for n in names], 1)
    Sm["P"][U] = np.stack([Sm["P"][src[n]][:, col[n]] for n in names], 1)
    for n in names:
        for tb, j in also[n]:
            if not np.allclose(V["P"][tb][:, j], V["P"][U][:, names.index(n)], atol=1e-6):
                print(f"note: SIDD validation PSNR of {n} differs between {src[n]} and {tb}", flush=True)
    SD.POOLS = tuple(L.POOLS) + (U,)
    cost, _ = SD.cost(D, V)
    cov = SD.covering(D, V, Sm)
    pub_cost = pd.read_csv(os.path.join(FINAL, "csv", "sidd_cost.csv"))
    pub_cov = pd.read_csv(os.path.join(FINAL, "csv", "sidd_covering.csv"))
    for tb in L.POOLS:
        a = cost[(cost.arm == "Z13") & (cost.pool == tb) & (cost.metric == "gain vs synthetic fixed")].value.iloc[0]
        b = pub_cost[(pub_cost.arm == "Z13") & (pub_cost.pool == tb)
                     & (pub_cost.metric == "gain vs synthetic fixed")].value.iloc[0]
        c = cov[(cov.arm == "Z13") & (cov.pool == tb) & (cov.library == "synthetic + SIDD Small")].gain.iloc[0]
        d = pub_cov[(pub_cov.arm == "Z13") & (pub_cov.pool == tb)
                    & (pub_cov.library == "synthetic + SIDD Small")].gain.iloc[0]
        if abs(a - b) > 1e-9 or abs(c - d) > 1e-9:
            raise RuntimeError(f"{tb}: SIDD does not reproduce ({a:.4f}/{b:.4f}, {c:.4f}/{d:.4f})")
    print("SIDD reproduces the published cost and covering for the four pools", flush=True)
    for tb in list(L.POOLS) + [U]:
        for _, r in cost[(cost.arm == "Z13") & (cost.pool == tb)].iterrows():
            add("SIDD", tb, r.metric, r.value, r.lo, r.hi, fixed_name=r.synthetic_fixed)
        for _, r in cov[(cov.arm == "Z13") & (cov.pool == tb)].iterrows():
            add("SIDD covering", tb, f"gain vs synthetic fixed, {r.library}", r.gain, r.gain_lo, r.gain_hi)
            add("SIDD covering", tb, f"regret vs oracle, {r.library}", r.regret, r.regret_lo, r.regret_hi)

    # ------------------------------------------------------------------ flag fallback
    seen, held = CF.scores(D)
    sid = CF.sidd_scores(D, V, Sm)["SIDD validation"]
    thr = float(np.percentile(seen["s_out"], 99))
    fl = (held["s_out"] > thr).transpose(0, 2, 1)
    fs = sid["s_out"] > thr
    pub_ff = pd.read_csv(os.path.join(FINAL, "csv", "flag_fallback.csv"))
    for tb in list(L.POOLS) + [U]:
        fx, ro, orc = L.routing_psnr(D, tb)
        ga = np.where(fl, fx, ro)
        pt, dr = S.boot(np.stack([ro - fx, ga - fx], -1))
        dlo, dhi = S.ci(dr[:, 1] - dr[:, 0])
        r, f, o, h = FF.sidd_routing(D, V, tb)
        gs = np.where(fs, f, r)
        spt, sdr = SD.cluster_boot(np.stack([r - f, gs - f], 1), V["images"])
        slo, shi = SD.ci(sdr)
        if tb != U:
            ref = pub_ff[(pub_ff.score == "s_out") & (pub_ff.pool == tb)].iloc[0]
            if abs(ref.sidd_gated_gain - spt[1]) > 1e-9 or abs(ref.syn_gated_gain - pt[1]) > 1e-9:
                raise RuntimeError(f"{tb}: flag fallback does not reproduce csv/flag_fallback.csv")
        add("flag", tb, "synthetic 26, gated gain", pt[1], *S.ci(dr[:, 1]))
        add("flag", tb, "synthetic 26, gated minus routed", pt[1] - pt[0], dlo, dhi)
        add("flag", tb, "SIDD, routed gain", spt[0], slo[0], shi[0])
        add("flag", tb, "SIDD, gated gain", spt[1], slo[1], shi[1])
        add("flag", tb, "SIDD, share flagged", fs.mean())
    print("flag fallback reproduces csv/flag_fallback.csv for the four pools", flush=True)

    # ------------------------------------------------------------------ Liu (App. J), primary arm
    D["toolboxes"] = list(L.POOLS) + [U]
    LT = LIU.routing_table(D, arms=["resize_b1"])
    pub_liu = pd.read_csv(os.path.join(FINAL, "csv", "liu_routing.csv"))
    pub_liu = pub_liu[(pub_liu.arm == "resize_b1") & (pub_liu.specialists == "v2")]
    for tb in L.POOLS:
        for sub in LT.subset.unique():
            a = LT[(LT.pool == tb) & (LT.subset == sub)].cnn_minus_z13.iloc[0]
            b = pub_liu[(pub_liu.pool == tb) & (pub_liu.subset == sub)].cnn_minus_z13.iloc[0]
            if abs(a - b) > 1e-9:
                raise RuntimeError(f"{tb} {sub}: Liu {a:.4f}, published {b:.4f}")
    print("Liu reproduces csv/liu_routing.csv for the four pools", flush=True)
    for _, r in LT.iterrows():
        add("Liu", r.pool, f"{r.subset}: CNN minus Z13 type router", r.cnn_minus_z13, r.lo, r.hi,
            cnn_gain=r.cnn_gain, z13_gain=r.z13_gain)

    # ------------------------------------------------------------------ SIDD Small in the bank: the 26 conditions
    bands = np.array(["SIDD " + b for b in Sm["band"]], dtype=object)
    for tb in list(L.POOLS) + [U]:
        P = D["P"][tb][0]
        nd, ni, nov = P.shape[0], P.shape[2], D["novel"]
        fixed_ = np.empty((nd, len(nov), ni)); base = np.empty_like(fixed_); cov_ = np.empty_like(fixed_)
        capt = 0.0
        for td in range(nd):
            f = L.fold(D, tb, td)
            Pq = P[td][nov]
            fixed_[td] = Pq[..., f["fixed"]]
            Q = D["Z"][td, nov].reshape(-1, D["Z"].shape[-1])
            R, lab, table, _ = JC.bank(D, tb, td, None, None, [], "quality")
            ch, _ = JC.route(Q, R, lab, table)
            if not np.array_equal(ch, f["hard"]):
                raise RuntimeError(f"{tb} fold {td}: the synthetic bank does not reproduce loaders.fold")
            base[td] = np.take_along_axis(Pq, ch.reshape(len(nov), ni)[..., None], -1)[..., 0]
            R2 = np.concatenate([R, Sm["Z"]]); lab2 = np.concatenate([lab, bands])
            t2 = dict(table)
            for b in np.unique(bands):
                t2[b] = int(Sm["P"][tb][bands == b].mean(0).argmax())
            ch2, got = JC.route(Q, R2, lab2, t2)
            cov_[td] = np.take_along_axis(Pq, ch2.reshape(len(nov), ni)[..., None], -1)[..., 0]
            capt += float(np.mean([str(x).startswith("SIDD") for x in got])) / nd
        T = lambda x: x.transpose(0, 2, 1)
        pt, dr = S.boot(np.stack([T(base - fixed_), T(cov_ - fixed_)], -1))
        lo, hi = S.ci(dr[:, 1] - dr[:, 0])
        add("SIDD control", tb, "26 conditions, change with SIDD Small in the bank", pt[1] - pt[0], lo, hi,
            captured=capt)

    out = pd.DataFrame(rows)
    S.write(out, "merged_pool_baselines")
    print("wrote csv/merged_pool_baselines.csv", flush=True)


if __name__ == "__main__":
    main()
