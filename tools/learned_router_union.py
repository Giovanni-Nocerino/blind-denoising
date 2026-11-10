"""The learned-router baseline on the merged pool of all 36 distinct candidates.

    python tools/learned_router_union.py --folds 0-9 --workers 10   # the 10 held-out domains
    python tools/learned_router_union.py --combine                  # bootstrap, write the tables
    python tools/learned_router_union.py --smoke                    # two cheap arms, one fold

On the cluster: experiments/learned_router/run_union.sbatch.

POST-FREEZE ANALYSIS, declared as such. Written on 10 November 2026 to complete the comparison of
D13 1-NN with learned routers (reviewer eBVG, question 3) on the merged pool of tools/merged_pool.py,
the pool the co-authors asked for. Everything except the pool is tools/learned_router.py unchanged:
the same four learners, the same grids, both nested selection rules, the same leave-one-domain-out
folds and the same paired bootstrap (stats.boot, 5000 replicates, seed 20260915). The pool is
merged_pool.build_union, and the 1-NN arm must reproduce the published merged-pool gain.

Writes csv/learned_router_union.csv and csv/learned_router_union_selection.csv, and the matching
tables/*.tex. Parts go to experiments/learned_router/parts_union.
"""
from __future__ import annotations

import argparse, io, os, sys, warnings
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import learned_router as LR                     # sets the working directory to the bundle root
import merged_pool as MP
import loaders as L
import stats as S
from sklearn.exceptions import ConvergenceWarning

POOL = "union_36"
LABEL = "Merged (36)"
PUBLISHED_UNION_GAIN = 1.2017359941194066       # csv/merged_pool.csv, routed gain of union_36
PARTS = os.path.join("experiments", "learned_router", "parts_union")


def load():
    D = L.load_discrete()
    Pu, names = MP.build_union(D)
    return dict(D, P={**D["P"], POOL: (Pu, names)})


def part(td, out_dir):
    D = load()
    vals, sel = LR.one_fold(D, POOL, td)
    os.makedirs(out_dir, exist_ok=True)
    tmp = os.path.join(out_dir, f"{POOL}_{td}.tmp.npz")
    np.savez(tmp, **{k: vals[k] for k in LR.ALL}, sel=pd.DataFrame(sel).to_json(orient="records"))
    os.replace(tmp, os.path.join(out_dir, f"{POOL}_{td}.npz"))
    LR.log(f"{POOL} fold {td} -> {out_dir}")


def combine(parts_dir, n_boot=S.N_BOOT):
    D = load()
    stacks, sel_rows = {k: [] for k in LR.ALL}, []
    for td in range(D["Z"].shape[0]):
        p = os.path.join(parts_dir, f"{POOL}_{td}.npz")
        if not os.path.exists(p): raise FileNotFoundError(p)
        z = np.load(p, allow_pickle=False)
        for k in LR.ALL: stacks[k].append(z[k])
        sel_rows += pd.read_json(io.StringIO(str(z["sel"])), orient="records").to_dict("records")
    vals = {k: np.stack(v).transpose(0, 2, 1) for k, v in stacks.items()}       # (dom, img, cond)
    T = S.compare(vals, reference="calibration-fixed", router="D13 1-NN", oracle="oracle",
                  calls={k: 1 for k in LR.ALL[:-1]}, n_boot=n_boot)
    g = float(T.loc[T.arm == "D13 1-NN", "gain"].iloc[0])
    if abs(g - PUBLISHED_UNION_GAIN) > 1e-9:
        raise RuntimeError(f"1-NN gives {g:.6f}, published {PUBLISHED_UNION_GAIN:.6f}")
    T.insert(0, "pool_label", LABEL); T.insert(0, "pool", POOL)
    S.write(T, "learned_router_union")
    S.write(pd.DataFrame(sel_rows), "learned_router_union_selection")
    LR.log(f"1-NN reproduces +{g:.3f} dB; wrote csv/learned_router_union*.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="ridge and lr_direct, one fold, no bootstrap")
    ap.add_argument("--folds", help="a range of held-out domains, e.g. 0-9")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--parts", default=PARTS)
    ap.add_argument("--combine", action="store_true")
    a = ap.parse_args()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    if a.smoke:
        vals, sel = LR.one_fold(load(), POOL, 0, arms=["ridge_psnr", "lr_direct"])
        for k, v in vals.items():
            print(f"   {k:26s} gain {(v - vals['calibration-fixed']).mean():+.3f}")
        print(pd.DataFrame(sel).to_string(index=False))
    elif a.folds:
        lo, hi = (int(x) for x in a.folds.split("-"))
        jobs = [(td, a.parts) for td in range(lo, hi + 1)
                if not os.path.exists(os.path.join(a.parts, f"{POOL}_{td}.npz"))]
        LR.log(f"{len(jobs)} folds to run with {a.workers} workers")
        from multiprocessing import Pool
        with Pool(a.workers) as pool:
            pool.starmap(part, jobs, chunksize=1)
    elif a.combine:
        combine(a.parts)
    else:
        ap.error("choose --smoke, --folds or --combine")


if __name__ == "__main__":
    main()
