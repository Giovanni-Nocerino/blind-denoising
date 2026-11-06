"""Does a router trained on the calibration labels beat 1-NN retrieval over them?

    python tools/learned_router.py --tasks 0-19 --workers 6   # folds 0-19 of the 40 (pool, fold) pairs
    python tools/learned_router.py --combine                  # bootstrap the 40 parts, write the tables
    python tools/learned_router.py --smoke                    # two cheap arms, one fold, no bootstrap

On the cluster: experiments/learned_router/run.sbatch, two array tasks of 20 folds each.

POST-FREEZE ANALYSIS, declared as such. It was written on 6 November 2026 in answer to the ICLR 2027
reviewer eBVG, question 3: "a learned router using exactly the same data and supervision seems
like a very natural baseline". An earlier run with logistic regression existed
(experiments/discrete/z13_analysis.py, `learned`). It used the v1 specialists and was left out of
the paper. This script redoes it with the v2 specialists and adds two more flexible learners.
The frozen protocol is unchanged: same tensors, same leave-one-domain-out folds, same cell mean,
same paired bootstrap (stats.boot, 5000 replicates, seed 20260915).

SAME DATA. Every learner sees what the 1-NN router sees and nothing more: D13 of the 14 calibration
conditions on the nine training domains of the fold, standardised with that fold's statistics, plus
PSNR of every candidate on those images. The held-out domain contributes only queries, and the 26
held-out conditions are never used for training or for choosing hyperparameters.

ARMS:

    D13 1-NN         the paper's router (loaders.fold `hard`), the reference. No hyperparameter.
    lr_condition     multinomial logistic regression D13 -> calibration condition, then that
                     condition's best candidate. Same output space as 1-NN.
    lr_direct        multinomial logistic regression D13 -> the best candidate of each IMAGE
    gbm_direct       histogram gradient boosting D13 -> the best candidate of each image
    ridge_psnr       ridge regression from degree-2 polynomial features of D13 to each
                     candidate's PSNR relative to the image mean over candidates; run the argmax.
                     This is the quality-regression form of a learned router.

TWO HYPERPARAMETER SELECTION RULES, both nested inside each outer fold. Every learned arm is reported
under both. The criterion is always the realised mean PSNR of the selected candidates on the inner
held-out images.

    [domain]     inner leave-one-training-domain-out: train on 8 domains x 14 calibration
                 conditions, score on the ninth domain's 14 calibration conditions. This selects
                 for new photographs of KNOWN conditions.
    [condition]  inner leave-one-calibration-condition-out: train on 9 domains x 13 conditions,
                 score on the 9 domains' images of the fourteenth. This selects for conditions
                 the learner has not seen, which is what the 26 held-out conditions are. Added
                 after the first run, which used [domain] only, showed lr_direct on the hybrid
                 pool beating 1-NN by +0.170 dB at C = 0.01, a value [domain] never selects.

GRIDS. Widened after the first run, where some choices fell on the edges; fixed before this run:

    lr_*        C in {1e-4, 1e-3, 0.01, 0.1, 1, 10, 100, 1000}
    gbm_direct  learning_rate in {0.03, 0.1, 0.3} x max_leaf_nodes in {7, 31, 63}, 200 iterations,
                no early stopping, random_state 0
    ridge_psnr  alpha in {0.01, 0.1, 1, 10, 100, 1000, 10000}

Each selection is written out, and a choice on the edge of its grid is flagged. The strong end of the
lr and ridge grids is not an arbitrary edge: as C -> 0 or alpha -> infinity the learner tends to a
constant choice (the majority class, or the candidate best on average), so a selection there
means the rule prefers not to route at all.

The first run (narrower grids, [domain] only) is kept in experiments/learned_router/parts_run1.
This run's parts are in experiments/learned_router/parts.

Writes csv/learned_router.csv (the arm table with paired differences against 1-NN),
csv/learned_router_selection.csv, and the matching tables/*.tex.
"""
from __future__ import annotations

import argparse, io, os, sys, time, warnings
import numpy as np
import pandas as pd

FINAL = os.path.abspath("..") if os.path.isdir(os.path.join("..", "lib")) else os.getcwd()
os.chdir(FINAL); sys.path.insert(0, os.path.join(FINAL, "lib"))

import loaders as L
import stats as S

from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import PolynomialFeatures
from sklearn.exceptions import ConvergenceWarning

POOLS = ("classical_11", "specialists_14", "sota_8", "mixed_best_18")
_C = (1e-4, 1e-3, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
GRIDS = {
    "lr_condition": [dict(C=c) for c in _C],
    "lr_direct":    [dict(C=c) for c in _C],
    "gbm_direct":   [dict(learning_rate=lr, max_leaf_nodes=m) for lr in (0.03, 0.1, 0.3)
                     for m in (7, 31, 63)],
    "ridge_psnr":   [dict(alpha=a) for a in (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)],
}
RULES = ("domain", "condition")
PUBLISHED_GAIN = {"classical_11": 1.3634517756881428, "specialists_14": 1.5772829581195444,
                  "sota_8": 0.14239858933676872, "mixed_best_18": 0.9857558722818381}

t0 = time.time()
def log(m): print(f"[{time.time() - t0:7.1f}s] {m}", flush=True)


def _edge(grid, g):
    """True when the choice sits at an extreme of any axis of the grid."""
    hp = grid[g]
    return any(hp[k] in (min(h[k] for h in grid), max(h[k] for h in grid)) for k in hp)


# ------------------------------------------------------------------ one learner
def _fit(arm, hp, X, y_cond, Ptr):
    """Fit `arm` on standardised descriptors X, condition labels y_cond and PSNR Ptr (n, K)."""
    if arm == "lr_condition":
        return LogisticRegression(C=hp["C"], max_iter=10000).fit(X, y_cond)
    if arm in ("lr_direct", "gbm_direct"):
        y = Ptr.argmax(1)
        if len(np.unique(y)) < 2: return ("const", int(y[0]))
        if arm == "lr_direct":
            return LogisticRegression(C=hp["C"], max_iter=10000).fit(X, y)
        return HistGradientBoostingClassifier(learning_rate=hp["learning_rate"],
                                              max_leaf_nodes=hp["max_leaf_nodes"], max_iter=200,
                                              early_stopping=False, random_state=0).fit(X, y)
    if arm == "ridge_psnr":
        pf = PolynomialFeatures(2, include_bias=False).fit(X)
        Y = Ptr - Ptr.mean(1, keepdims=True)
        return (pf, Ridge(alpha=hp["alpha"]).fit(pf.transform(X), Y))
    raise KeyError(arm)


def _select(arm, model, X, best_for_cond):
    """Candidate column chosen for each row of X. best_for_cond maps the condition labels the
    model was trained on (0..n-1) to candidate columns."""
    if isinstance(model, tuple) and model[0] == "const":
        return np.full(len(X), model[1])
    if arm == "lr_condition":
        return best_for_cond[model.predict(X)]
    if arm in ("lr_direct", "gbm_direct"):
        return model.predict(X).astype(int)
    if arm == "ridge_psnr":
        pf, r = model
        return r.predict(pf.transform(X)).argmax(1)
    raise KeyError(arm)


def _xy(D, P, dom, conds, mu, sd):
    """Standardised descriptors, condition labels 0..len(conds)-1 and PSNR, for the given domains
    and condition indices (into the full 40-condition axis)."""
    Z = D["Z"]
    X = ((Z[dom][:, conds] - mu) / sd).reshape(-1, Z.shape[-1])
    y = np.tile(np.repeat(np.arange(len(conds)), Z.shape[2]), len(dom))
    Pt = P[dom][:, conds].reshape(-1, P.shape[-1])
    return X, y, Pt


def _std(D, dom, conds):
    A = D["Z"][dom][:, conds].reshape(-1, D["Z"].shape[-1])
    mu, sd = A.mean(0), A.std(0)
    return mu, np.where(sd == 0, 1.0, sd)


def _inner_splits(D, tr, rule):
    """(train domains, train conditions, score domains, score conditions) for each inner split."""
    lib = np.asarray(D["lib"])
    if rule == "domain":
        for u in tr:
            yield np.array([d for d in tr if d != u]), lib, np.array([u]), lib
    elif rule == "condition":
        for c in lib:
            yield tr, lib[lib != c], tr, np.array([c])
    else:
        raise KeyError(rule)


def learned_fold(D, tb, td, f, arm, rule):
    """One outer fold: inner selection over the grid, refit on all nine domains, predict queries."""
    P, _ = D["P"][tb]
    grid = GRIDS[arm]
    scores = np.zeros(len(grid))
    for dtr, ctr, dsc, csc in _inner_splits(D, f["tr"], rule):
        # standardisation and the condition -> candidate table from the inner training part only
        mu, sd = _std(D, dtr, ctr)
        bfc = P[dtr][:, ctr].mean(axis=(0, 2)).argmax(1)
        X, y, Pt = _xy(D, P, dtr, ctr, mu, sd)
        Xs, _, Ps = _xy(D, P, dsc, csc, mu, sd)
        for g, hp in enumerate(grid):
            s = _select(arm, _fit(arm, hp, X, y, Pt), Xs, bfc)
            scores[g] += Ps[np.arange(len(s)), s].mean()
    g = int(scores.argmax())
    lib = np.asarray(D["lib"])
    X, y, Pt = _xy(D, P, f["tr"], lib, f["mu"], f["sd"])
    m = _fit(arm, grid[g], X, y, Pt)
    Q = (D["Z"][td, D["novel"]].reshape(-1, D["Z"].shape[-1]) - f["mu"]) / f["sd"]
    return _select(arm, m, Q, f["best_for_lib"]), grid[g], _edge(grid, g)


# ------------------------------------------------------------------ driver
ARMS = list(GRIDS)
LEARNED = [f"{a} [{r}]" for r in RULES for a in ARMS]
ALL = ["calibration-fixed", "D13 1-NN", *LEARNED, "oracle"]


def one_fold(D, tb, td, arms=ARMS, rules=RULES):
    """PSNR of every arm on the held-out domain's 26 x 30 queries, plus the selection records."""
    nc, ni = len(D["novel"]), D["Z"].shape[2]
    f = L.fold(D, tb, td)
    Pq = f["Pq"]                                                           # (nc*ni, K)
    rows = np.arange(len(Pq))
    vals = {"calibration-fixed": Pq[:, f["fixed"]], "D13 1-NN": Pq[rows, f["hard"]],
            "oracle": Pq.max(1)}
    sel = []
    for rule in rules:
        for arm in arms:
            s, hp, edge = learned_fold(D, tb, td, f, arm, rule)
            vals[f"{arm} [{rule}]"] = Pq[rows, s]
            sel.append(dict(pool=tb, test_domain=td, arm=arm, rule=rule, **hp, on_grid_edge=edge,
                            agrees_with_1nn=float((s == f["hard"]).mean())))
    return {k: v.reshape(nc, ni) for k, v in vals.items()}, sel


def part(tb, td, out_dir):
    """One (pool, fold). Writes <out_dir>/<pool>_<fold>.npz."""
    D = L.load_discrete()
    vals, sel = one_fold(D, tb, td)
    os.makedirs(out_dir, exist_ok=True)
    tmp = os.path.join(out_dir, f"{tb}_{td}.tmp.npz")
    np.savez(tmp, **{k: vals[k] for k in ALL}, sel=pd.DataFrame(sel).to_json(orient="records"))
    os.replace(tmp, os.path.join(out_dir, f"{tb}_{td}.npz"))
    log(f"{tb} fold {td} -> {out_dir}")


def combine(parts_dir, n_boot=S.N_BOOT):
    """Read the 40 parts, bootstrap per pool, check 1-NN against the published gain, write tables."""
    D = L.load_discrete()
    nd = D["Z"].shape[0]
    tables, sel_rows = [], []
    for tb in POOLS:
        stacks = {k: [] for k in ALL}
        for td in range(nd):
            p = os.path.join(parts_dir, f"{tb}_{td}.npz")
            if not os.path.exists(p): raise FileNotFoundError(p)
            z = np.load(p, allow_pickle=False)
            for k in ALL: stacks[k].append(z[k])
            sel_rows += pd.read_json(io.StringIO(str(z["sel"])), orient="records").to_dict("records")
        vals = {k: np.stack(v).transpose(0, 2, 1) for k, v in stacks.items()}   # (dom, img, cond)
        T = S.compare(vals, reference="calibration-fixed", router="D13 1-NN", oracle="oracle",
                      calls={k: 1 for k in ALL[:-1]}, n_boot=n_boot)
        g = float(T.loc[T.arm == "D13 1-NN", "gain"].iloc[0])
        if abs(g - PUBLISHED_GAIN[tb]) > 1e-9:
            raise RuntimeError(f"{tb}: 1-NN gives {g:.6f}, published {PUBLISHED_GAIN[tb]:.6f}")
        T.insert(0, "pool_label", L.POOL_LABEL[tb]); T.insert(0, "pool", tb)
        tables.append(T)
        log(f"{L.POOL_LABEL[tb]}: 1-NN reproduces +{g:.3f} dB")
    S.write(pd.concat(tables, ignore_index=True), "learned_router")
    S.write(pd.DataFrame(sel_rows), "learned_router_selection")
    log("wrote csv/learned_router.csv and csv/learned_router_selection.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="ridge and lr_direct, one fold, no bootstrap")
    ap.add_argument("--part", nargs=2, metavar=("POOL", "FOLD"))
    ap.add_argument("--tasks", help="a range of indices 0-39 -> (pool, fold), e.g. 0-19")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--parts", default=os.path.join("experiments", "learned_router", "parts"))
    ap.add_argument("--combine", action="store_true")
    a = ap.parse_args()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    if a.smoke:
        D = L.load_discrete()
        vals, sel = one_fold(D, "mixed_best_18", 0, arms=["ridge_psnr", "lr_direct"])
        for k, v in vals.items():
            print(f"   {k:26s} gain {(v - vals['calibration-fixed']).mean():+.3f}")
        print(pd.DataFrame(sel).to_string(index=False))
    elif a.tasks:
        lo, hi = (int(x) for x in a.tasks.split("-"))
        jobs = [(POOLS[t // 10], t % 10, a.parts) for t in range(lo, hi + 1)
                if not os.path.exists(os.path.join(a.parts, f"{POOLS[t // 10]}_{t % 10}.npz"))]
        log(f"{len(jobs)} folds to run with {a.workers} workers")
        from multiprocessing import Pool
        with Pool(a.workers) as pool:
            pool.starmap(part, jobs, chunksize=1)
    elif a.part:
        part(a.part[0], int(a.part[1]), a.parts)
    elif a.combine:
        combine(a.parts)
    else:
        ap.error("choose --smoke, --tasks, --part or --combine")


if __name__ == "__main__":
    main()
