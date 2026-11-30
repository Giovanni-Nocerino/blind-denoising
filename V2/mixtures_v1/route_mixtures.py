#!/usr/bin/env python3
"""Route the 13,500 mixture cells against the 60-level parametric bank (CPU, seconds). POST-FREEZE.

    python route_mixtures.py [--descriptor d13]

Inputs: results/mixtures_scores36.npz (PSNR and no-reference scores, from the cluster),
results/desc_<descriptor>.npz (descriptors.py) and the parametric bank (submission/lib/parametric,
18,000 cells, photographs at sorted positions 31-60, with the v2 specialists joined by key).

Rule, identical to the paper's, leave-one-domain-out over the ten content domains: the nine other
domains' bank cells fix the standardisation, the best candidate of each of the 60 bank conditions
(mean PSNR) and the calibration-fixed candidate (best mean PSNR over the whole fold bank). A query
takes the best candidate of its nearest reference's condition (1-NN, Euclidean, standardised).

Out-of-support flag: s_out = -max_c log N(z; mu_c, LedoitWolf_c) over the 60 bank conditions of the
fold; threshold = 99th percentile of s_out on the held-out domain's own BANK cells, pooled over
folds, so it flags 1 percent of bank cells by construction.

Arms, all as PSNR differences against calibration-fixed, per cell, cell mean, paired bootstrap over
domains and photographs (stats.boot, 5000, seed 20260915; the 45 pairs are the suite):
  routed      the descriptor router
  oracle      best of the 36 on each cell
  niqe, clipiqa+, sure   pick the candidate with the best no-reference score on the cell itself
  component   best of the two component labels' bank winners (an oracle that knows the two
              components and picks the better one: what a perfect single-component identifier gets)

Strata, fixed by the families before looking at results: pairs with impulse (9), pairs with banding
or anisotropic and no impulse (15), the other 21 (additive, scene-dependent and smooth correlated).

Writes results/route_<descriptor>_cells.csv, _summary.csv, _pairs.csv.
"""
from __future__ import annotations
import argparse, os, sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

HERE = Path(__file__).resolve().parent
SUB = HERE.parent.parent / "submission"
sys.path[:0] = [str(HERE), str(SUB / "lib"), str(SUB / "tools")]
import mixture_design as MD                                          # noqa: E402

STRATA = {"impulse": lambda a, b: "impulse" in (a, b),
          "banding/aniso": lambda a, b: "impulse" not in (a, b) and bool({a, b} & {"banding", "anisotropic"}),
          "other": lambda a, b: not ({a, b} & {"impulse", "banding", "anisotropic"})}


def stratum(a, b):
    return next(k for k, f in STRATA.items() if f(a, b))


#: Post-hoc secondary subset (30 Nov 2026, chosen after seeing per-pair D13 results): pairs whose
#: combination has a physical counterpart in camera noise models.
SENSOR8 = ["gaussian+poisson", "gaussian+banding", "poisson+banding", "gaussian+impulse",
           "poisson+impulse", "gaussian+correlated", "poisson+correlated", "gaussian+speckle"]


def load_bank(names36, descriptor="d13"):
    cwd = os.getcwd(); os.chdir(SUB)
    import parametric as PR, merged_pool as MP
    rows, P, Z, meta, union = PR.assemble()
    z = np.load("../Experiments/specialists_v2/results/tensors/parametric_specialists_v2.npz", allow_pickle=True)
    os.chdir(cwd)
    kv = {str(k): i for i, k in enumerate(z["keys"])}
    idx = np.array([kv[f"{r['condition_id']}|{r['domain_name']}|{r['image_id']}"] for r in rows])
    Pall = np.concatenate([P, np.asarray(z["P"], float)[idx]], 1)
    names = [MP.ALIASES.get(str(n), str(n)) for n in union] + [str(n) for n in z["names"]]
    col = [names.index(n) for n in names36]
    cond = np.array([r["condition_id"] for r in rows])
    dom = np.array([r["domain_name"] for r in rows])
    Z = np.asarray(Z, float)
    if descriptor != "d13":
        bz = np.load(HERE / "results" / f"bank_{descriptor}.npz", allow_pickle=True)
        assert [str(k) for k in bz["keys"]] == [f"{r['condition_id']}|{r['domain_name']}|{r['image_id']}" for r in rows]
        Z = np.asarray(bz["Z"], float)
    return Pall[:, col], Z, cond, dom


def qda(Rs, lab, k):
    fits = []
    for l in range(k):
        C = LedoitWolf().fit(Rs[lab == l]).covariance_
        fits.append((Rs[lab == l].mean(0), np.linalg.cholesky(C)))
    def s_out(Q):
        ll = np.empty((len(Q), k))
        for j, (m, Lc) in enumerate(fits):
            zz = np.linalg.solve(Lc, (Q - m).T)
            ll[:, j] = -0.5 * (zz ** 2).sum(0) - np.log(np.diag(Lc)).sum()
        return -ll.max(1)
    return s_out


def main(a):
    import stats as S
    R = HERE / "results"
    sc = np.load(R / "mixtures_scores36.npz", allow_pickle=True)
    ds = np.load(R / f"desc_{a.descriptor}.npz", allow_pickle=True)
    rows = MD.load_manifest()
    keys = [r["row_key"] for r in rows]
    sha = MD.MANIFEST_SHA.read_text().strip()
    for f in (sc, ds):
        assert [str(k) for k in f["row_keys"]] == keys and str(f["manifest_sha256"]) == sha
    names = [str(n) for n in sc["names"]]; assert names == MD.UNION36
    P = sc["P"]; Zm = ds["Z"]
    m = pd.DataFrame(rows)[["pair", "fam_a", "fam_b", "domain", "domain_name", "image_id"]]

    Pb, Zb, cond, dom = load_bank(names, a.descriptor)
    conds = sorted(set(cond)); ci = np.array([conds.index(c) for c in cond])
    domains = sorted(set(dom)); assert domains == sorted(set(m.domain_name))
    assert all(sorted(set(m.domain_name))[d] == n for d, n in zip(m.domain, m.domain_name))

    # NR picks need no calibration
    pick = {}
    for k in ("niqe", "clipiqa+", "sure"):
        Sx = sc[f"S_{k}"]; lb = bool(dict(zip(map(str, sc["metrics"]), sc["lower_better"])).get(k, True)) if k != "sure" else True
        pick[k] = Sx.argmin(1) if lb else Sx.argmax(1)

    n = len(rows); ar = np.arange(n)
    out = {k: np.empty(n) for k in ("fixed", "routed", "component", "d1", "s_out")}
    out_i = {k: np.empty(n, int) for k in ("fixed_i", "routed_i", "nn_cond")}
    bank_s = []
    for td, dn in enumerate(domains):
        tr = dom != dn
        Rz = Zb[tr]; mu = Rz.mean(0); sd = Rz.std(0); sd = np.where(sd < 1e-12, 1, sd)
        Rs = (Rz - mu) / sd; lab = ci[tr]
        best = np.array([Pb[tr][lab == l].mean(0).argmax() for l in range(len(conds))])
        fixed = int(Pb[tr].mean(0).argmax())
        s_out = qda(Rs, lab, len(conds))
        bank_s.append(s_out((Zb[~tr] - mu) / sd))
        q = np.where(m.domain_name.values == dn)[0]
        Q = (Zm[q] - mu) / sd
        d2 = (Q ** 2).sum(1)[:, None] - 2 * Q @ Rs.T + (Rs ** 2).sum(1)[None]
        nn = d2.argmin(1)
        out["d1"][q] = np.sqrt(np.maximum(d2[np.arange(len(q)), nn], 0))
        out["s_out"][q] = s_out(Q)
        out_i["nn_cond"][q] = lab[nn]
        out_i["routed_i"][q] = best[lab[nn]]; out_i["fixed_i"][q] = fixed
        ca = np.array([best[conds.index(f"{x}_v3L3")] for x in m.fam_a.values[q]])
        cb = np.array([best[conds.index(f"{x}_v3L3")] for x in m.fam_b.values[q]])
        out["component"][q] = np.maximum(P[q, ca], P[q, cb])
    thr = float(np.percentile(np.concatenate(bank_s), 99))

    df = m.copy()
    df["stratum"] = [stratum(x, y) for x, y in zip(df.fam_a, df.fam_b)]
    df["fixed"] = P[ar, out_i["fixed_i"]]; df["routed"] = P[ar, out_i["routed_i"]]
    df["oracle"] = P.max(1); df["component"] = out["component"]
    for k, v in pick.items():
        df[k] = P[ar, v]
    df["fixed_name"] = [names[i] for i in out_i["fixed_i"]]
    df["routed_name"] = [names[i] for i in out_i["routed_i"]]
    df["oracle_name"] = [names[i] for i in P.argmax(1)]
    df["nn_cond"] = [conds[i] for i in out_i["nn_cond"]]
    df["nn_family"] = df.nn_cond.str.split("_v3L").str[0]
    df["nn_level"] = df.nn_cond.str.split("_v3L").str[1].astype(int)
    df["nn_is_component"] = (df.nn_family == df.fam_a) | (df.nn_family == df.fam_b)
    df["d1"] = out["d1"]; df["s_out"] = out["s_out"]; df["flag"] = df.s_out > thr
    df.to_csv(R / f"route_{a.descriptor}_cells.csv", index=False)

    ARMS = ["routed", "oracle", "niqe", "clipiqa+", "sure", "component"]
    pairs = [f"{x}+{y}" for x, y in MD.PAIRS]
    df["img"] = df.groupby("domain_name").image_id.rank(method="dense").astype(int) - 1
    df["pi"] = df.pair.map({p: i for i, p in enumerate(pairs)})

    def boot_rows(sub, label):
        pp = sorted(set(sub.pi))
        G = np.full((10, 30, len(pp), len(ARMS) + 4), np.nan)
        loc = {p: i for i, p in enumerate(pp)}
        V = np.stack([sub[k] - sub.fixed for k in ARMS]
                     + [sub.routed - sub.sure, sub.routed - sub.niqe, sub.routed - sub["clipiqa+"],
                        sub.routed - sub.component], 1)
        G[sub.domain.values, sub.img.values, sub.pi.map(loc).values] = V
        if np.isfinite(G).all():
            pt, dr = S.boot(G)
        else:   # ragged subset (flag): ratio of sums, same resampling units, seed and draw order
            M = np.isfinite(G[..., 0]); Gs = np.nan_to_num(G).sum(2); C = M.sum(2).astype(float)
            rng = np.random.default_rng(S.SEED)
            di = rng.integers(0, 10, size=(S.N_BOOT, 10)); ii = rng.integers(0, 30, size=(S.N_BOOT, 30))
            idx = (di[:, :, None], ii[:, None, :])
            pt = Gs.sum((0, 1)) / C.sum()
            dr = Gs[idx].sum((1, 2)) / np.maximum(C[idx].sum((1, 2)), 1)[:, None]
        lab = ARMS + ["routed-sure", "routed-niqe", "routed-clipiqa+", "routed-component"]
        r = dict(subset=label, n_cells=len(sub), fixed=sub.fixed.mean(), flagged=sub.flag.mean(),
                 nn_is_component=sub.nn_is_component.mean())
        for j, k in enumerate(lab):
            lo, hi = S.ci(dr[:, j])
            r[k] = pt[j]; r[k + "_lo"] = lo; r[k + "_hi"] = hi
        r["recovered"] = r["routed"] / r["oracle"]
        return r

    summ = [boot_rows(df, "all 45 pairs")]
    for s in STRATA:
        summ.append(boot_rows(df[df.stratum == s], f"stratum: {s}"))
    summ.append(boot_rows(df[df.pair.isin(SENSOR8)], "sensor/ISP 8 (post hoc)"))
    summ.append(boot_rows(df[~df.flag], "unflagged"))
    summ = pd.DataFrame(summ); summ.to_csv(R / f"route_{a.descriptor}_summary.csv", index=False)

    per = df.assign(**{f"g_{k}": df[k] - df.fixed for k in ARMS}).groupby("pair").agg(
        stratum=("stratum", "first"), fixed=("fixed", "mean"),
        **{f"g_{k}": (f"g_{k}", "mean") for k in ARMS},
        flag=("flag", "mean"), nn_comp=("nn_is_component", "mean"),
        nn_top=("nn_cond", lambda s: s.value_counts().index[0]),
        routed_top=("routed_name", lambda s: s.value_counts().index[0]),
        oracle_top=("oracle_name", lambda s: s.value_counts().index[0])).reindex(pairs)
    per.to_csv(R / f"route_{a.descriptor}_pairs.csv")

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
    print(f"flag threshold {thr:.2f} (99th pct of bank cells, LODO)")
    print("fixed candidate per fold:", df.groupby("domain_name").fixed_name.first().value_counts().to_dict())
    cols = ["subset", "n_cells", "fixed", "flagged", "nn_is_component"]
    for k in ARMS + ["routed-sure", "routed-niqe", "routed-clipiqa+", "routed-component"]:
        summ[k + " [CI]"] = [f"{p:+.2f} [{l:+.2f},{h:+.2f}]" for p, l, h in zip(summ[k], summ[k + "_lo"], summ[k + "_hi"])]
    print(summ[cols + ["recovered"]].round(3).to_string(index=False))
    print(summ[["subset"] + [k + " [CI]" for k in ARMS]].to_string(index=False))
    print(summ[["subset"] + [k + " [CI]" for k in ("routed-sure", "routed-niqe", "routed-clipiqa+", "routed-component")]].to_string(index=False))
    print(per.round(2).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--descriptor", default="d13")
    main(ap.parse_args())
