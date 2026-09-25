"""Stage C - the arbiter study. CPU, minutes, no denoiser and no image.

    python -m noisefp.b2v3_arbiter_analysis --out outputs/b2v3

Everything here is arithmetic on the two cached banks. K, the leakage weight and the pooling rule
are chosen by a NESTED loop - an inner leave-one-domain-out over the nine training domains of each
outer fold - so the held-out domain never participates in the choice that is then applied to it.
The selection is recorded per fold.

ARMS. Deployable: fixed (the baseline, gain 0 by definition), hard, anchored_niqe,
anchored_residual_nested, anchored_residual_k135. Diagnostic and labelled as such:
anchored_residual_oracle_profile - the criterion pointed at the TRUE condition's profile, which
needs a label the router cannot supply and is the ceiling of the criterion; pair_oracle - the
ceiling of any two-call arbiter; global_oracle - B=K.

The primary contrast is anchored_residual_nested minus anchored_niqe, family-macro, paired on the
same resampled domain lists.
"""
from __future__ import annotations
import argparse, json, os, pickle, time

import numpy as np

from noisefp import b2v3_design as D
from noisefp import b2v3_analysis as A
from noisefp import b2v3_arbiter as ARB

t0 = time.time()


def log(m):
    print(f"[{time.time() - t0:7.1f}s] {m}", flush=True)


# ------------------------------------------------------------------ banks
def load_banks(out_dir, rows):
    mhash = D.manifest_hash(rows)
    arb = os.path.join(out_dir, "arbiter")
    ref = np.load(os.path.join(arb, "reference_descriptors.npz"), allow_pickle=True)
    qry = np.load(os.path.join(arb, "query_descriptors.npz"), allow_pickle=True)
    for name, z in (("reference", ref), ("query", qry)):
        if str(z["manifest_hash"]) != mhash:
            raise RuntimeError(f"the {name} bank was built against a different manifest")
    key_of = {D.row_key(r): i for i, r in enumerate(rows)}
    ref_row = np.array([key_of[k] for k in ref["keys"]])
    ref_slot = np.full(len(rows), -1, dtype=np.int64)
    ref_slot[ref_row] = np.arange(len(ref_row))
    q_pair = {(key_of[k], int(c)): i for i, (k, c) in enumerate(zip(qry["keys"], qry["candidate"]))}
    return (dict(desc=np.asarray(ref["desc"], float), leak=np.asarray(ref["leak"], float),
                 slot=ref_slot),
            dict(desc=np.asarray(qry["desc"], float), leak=np.asarray(qry["leak"], float),
                 pair=q_pair))


def load_niqe(out_dir, rows, union):
    key_of = {D.row_key(r): i for i, r in enumerate(rows)}
    S = np.full((len(rows), len(union)), np.nan)
    for lvl, fam, dom in sorted({(int(r["level"]), r["family"], r["domain_name"]) for r in rows}):
        with open(os.path.join(out_dir, "cells", f"L{lvl}_{fam}_{dom}.pkl"), "rb") as fh:
            z = pickle.load(fh)
        if list(z["candidate_ids"]) != list(union):
            raise RuntimeError("candidate order differs in a cell file")
        for k, s in zip(z["row_keys"], np.asarray(z["niqe"], float)):
            S[key_of[k]] = s
    if not np.isfinite(S).all():
        raise RuntimeError("non-finite NIQE")
    return S


# ------------------------------------------------------------------ one configuration
def evaluate(cfg, P, S, Z13, meta, toolbox_idx, REF, QRY, grid, tie=ARB.TIE_TOL_RESIDUAL):
    """Per-query outcomes of every arm, for every (K, w, pooling) on the grid.

    Returns {"meta": ..., "arms": {(K, w, pooling): {toolbox: psnr of the residual-anchored pick}},
             "base": {toolbox: (psnr_hard, psnr_fixed, psnr_niqe, psnr_oracle_profile,
                                psnr_pair, psnr_global, family index)}}.
    """
    ft = ARB.fold_tables(P, Z13, meta, cfg["split"], cfg["train"], cfg["query"], toolbox_idx)
    if ft is None:
        return None
    ref_i, qry_i = ft["ref_i"], ft["qry_i"]
    order = ARB.neighbour_order(Z13, ref_i, qry_i)          # positions into ref_i
    nb_rows = ref_i[order]                                   # (n_q, n_ref) manifest rows
    slot = REF["slot"][nb_rows]                              # (n_q, n_ref) into the reference bank
    if (slot < 0).any():
        raise RuntimeError("a reference cell is missing from the reference bank")
    RD, RL = REF["desc"], REF["leak"]

    kmax = max(grid["K"])
    sl = slot[:, :kmax]
    cs1 = np.cumsum(RD[sl], axis=1)                          # (n_q, kmax, 13)
    cs2 = np.cumsum(RD[sl] ** 2, axis=1)
    cl1 = np.cumsum(RL[sl], axis=1)
    cl2 = np.cumsum(RL[sl] ** 2, axis=1)
    cond_nb = meta["condition"][nb_rows[:, :kmax]]

    # component profiles of this calibration set, for the `mix` pooling and the oracle ceiling
    def _stats(s_):
        sd = RD[s_].std(0)
        return (RD[s_].mean(0), np.where(sd < 1e-9, 1.0, sd),
                float(RL[s_].mean()), float(max(RL[s_].std(), 1e-3)))

    comp = {}
    for c in sorted(set(meta["condition"][ref_i].tolist())):
        comp[c] = _stats(REF["slot"][ref_i[meta["condition"][ref_i] == c]])
    # the true condition's profile is built from ITS OWN reference cells on the training domains,
    # whatever split it belongs to - this is the diagnostic ceiling, never a deployable arm
    train = np.isin(meta["domain"], list(cfg["train"]))
    truth = {}
    for c in sorted(set(meta["condition"][qry_i].tolist())):
        m = (meta["condition"] == c) & (meta["half"] == "calibration") & train
        truth[c] = _stats(REF["slot"][np.flatnonzero(m)])

    def prof_arrays(K, pooling):
        if pooling == "cells":
            mu = cs1[:, K - 1] / K
            var = cs2[:, K - 1] / K - mu ** 2
            lm = cl1[:, K - 1] / K
            lv = cl2[:, K - 1] / K - lm ** 2
        else:
            n_q = len(qry_i)
            mu = np.empty((n_q, RD.shape[1])); var = np.empty_like(mu)
            lm = np.empty(n_q); lv = np.empty(n_q)
            for i in range(n_q):
                cs, ws = np.unique(cond_nb[i, :K], return_counts=True)
                M = np.stack([comp[c][0] for c in cs]); Sd = np.stack([comp[c][1] for c in cs])
                Lm = np.array([comp[c][2] for c in cs]); Ls = np.array([comp[c][3] for c in cs])
                w = ws / ws.sum()
                mu[i] = (w[:, None] * M).sum(0)
                var[i] = (w[:, None] * (Sd ** 2 + M ** 2)).sum(0) - mu[i] ** 2
                lm[i] = (w * Lm).sum()
                lv[i] = (w * (Ls ** 2 + Lm ** 2)).sum() - lm[i] ** 2
        sd = np.sqrt(np.maximum(var, 1e-18)); sd = np.where(sd < 1e-9, 1.0, sd)
        ls = np.maximum(np.sqrt(np.maximum(lv, 0.0)), 1e-3)
        return mu, sd, lm, ls

    def desc_of(cands):
        idx = np.array([QRY["pair"][(int(q), int(j))] for q, j in zip(qry_i, cands)])
        return QRY["desc"][idx], QRY["leak"][idx]

    fam_index = {f: i for i, f in enumerate(D.FAMILY_ORDER)}
    fam = np.array([fam_index[f] for f in meta["family"][qry_i]])
    base, pairs = {}, {}
    for tb, (hard, fixed) in ft["tables"].items():
        fixed_arr = np.full(len(qry_i), fixed)
        dh, lh = desc_of(hard); df, lf = desc_of(fixed_arr)
        ph = P[qry_i, hard]; pf = P[qry_i, fixed]
        sh = S[qry_i, hard]; sf = S[qry_i, fixed]
        switched = hard != fixed
        take = switched & ((sf - sh) > ARB.TIE_TOL_NIQE)
        idx = toolbox_idx[tb]
        base[tb] = dict(fam=fam, hard=ph, fixed=pf,
                        niqe=np.where(take, ph, pf),
                        pair=np.maximum(ph, pf),
                        glob=P[np.ix_(qry_i, idx)].max(1),
                        switched=switched)
        pairs[tb] = (dh, lh, df, lf, ph, pf, switched)

        # diagnostic ceiling: the true condition's own profile
        tmu = np.stack([truth[c][0] for c in meta["condition"][qry_i]])
        tsd = np.stack([truth[c][1] for c in meta["condition"][qry_i]])
        tlm = np.array([truth[c][2] for c in meta["condition"][qry_i]])
        tls = np.maximum(np.array([truth[c][3] for c in meta["condition"][qry_i]]), 1e-3)
        mh = np.sqrt((((dh - tmu) / tsd) ** 2).sum(1)) + ARB.W_APRIORI * np.abs(lh - tlm) / tls
        mf = np.sqrt((((df - tmu) / tsd) ** 2).sum(1)) + ARB.W_APRIORI * np.abs(lf - tlm) / tls
        base[tb]["oracle_profile"] = np.where(switched & ((mf - mh) > tie), ph, pf)

    arms = {}
    for pooling in grid["pooling"]:
        for K in grid["K"]:
            mu, sd, lm, ls = prof_arrays(K, pooling)
            for tb, (dh, lh, df, lf, ph, pf, switched) in pairs.items():
                mh = np.sqrt((((dh - mu) / sd) ** 2).sum(1)); lhd = np.abs(lh - lm) / ls
                mf = np.sqrt((((df - mu) / sd) ** 2).sum(1)); lfd = np.abs(lf - lm) / ls
                for w in grid["w"]:
                    s_h = mh + w * lhd; s_f = mf + w * lfd
                    arms.setdefault((K, w, pooling), {})[tb] = np.where(
                        switched & ((s_f - s_h) > tie), ph, pf)
    return {"cfg": cfg, "base": base, "arms": arms}


# ------------------------------------------------------------------ aggregation
ARM_COLS = ["hard", "anchored_niqe", "anchored_residual_nested", "anchored_residual_k135",
            "anchored_residual_oracle_profile", "pair_oracle", "global_oracle"]


def family_macro(fam, v, n_fam=10):
    return float(np.mean([v[fam == f].mean() for f in range(n_fam) if (fam == f).any()]))


def _suff(per_dom, n_cols, n_fam=10):
    sums = np.zeros((len(per_dom), n_fam, n_cols))
    cnt = np.zeros((len(per_dom), n_fam))
    for d, blk in enumerate(per_dom):
        f = blk[:, 0].astype(int)
        for c in range(n_cols):
            np.add.at(sums[d, :, c], f, blk[:, c + 1])
        np.add.at(cnt[d], f, 1.0)
    return sums, cnt


def bootstrap(records, n_boot, seed, n_cols):
    rng = np.random.default_rng(seed)
    n_dom = len(next(iter(records.values())))
    picks = rng.integers(0, n_dom, size=(n_boot, n_dom))
    out = {}
    for key, per_dom in records.items():
        sums, cnt = _suff(per_dom, n_cols)
        Sb = sums[picks].sum(1); Cb = cnt[picks].sum(1)
        fam_draws = Sb / Cb[:, :, None]                    # (n_boot, n_fam, n_cols)
        draws = fam_draws.mean(1)                          # (n_boot, n_cols) family-macro
        fam_point = sums.sum(0) / cnt.sum(0)[:, None]      # (n_fam, n_cols)
        out[key] = {"point": fam_point.mean(0), "draws": draws,
                    "fam_point": fam_point, "fam_draws": fam_draws}
    return out


def ratio_ci(num, den, floor=0.05, lo=2.5, hi=97.5):
    """Percentile interval of a ratio of paired draws, undefined where the denominator vanishes."""
    r = np.where(np.abs(den) > floor, num / np.where(np.abs(den) > floor, den, 1.0), np.nan)
    if np.isnan(r).all():
        return np.nan, np.nan
    return float(np.nanpercentile(r, lo)), float(np.nanpercentile(r, hi))


def main(argv=None):
    ap = argparse.ArgumentParser(description="the residual-arbiter study, nested and bootstrapped")
    ap.add_argument("--out", default="outputs/b2v3")
    ap.add_argument("--n-boot", type=int, default=ARB.N_BOOT)
    ap.add_argument("--no-nested", action="store_true", help="skip the inner loop (diagnostic only)")
    a = ap.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt, pandas as pd
    plt.rcParams.update({"savefig.dpi": 300, "font.size": 8, "axes.grid": True, "grid.alpha": .16,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white"})

    arb = os.path.join(a.out, "arbiter")
    os.makedirs(arb, exist_ok=True)
    rows, P, Z13, meta, union = A.assemble(a.out)
    mhash = D.manifest_hash(rows)
    proto = ARB.protocol(mhash)
    ppath = os.path.join(arb, "protocol.json")
    if os.path.exists(ppath):
        old = json.load(open(ppath))
        if old["protocol_hash"] != proto["protocol_hash"]:
            raise RuntimeError("a frozen arbiter protocol with a different hash already exists; "
                               "refusing to report under a changed protocol")
    else:
        json.dump(proto, open(ppath, "w"), indent=2, sort_keys=True)
    log(f"protocol {proto['protocol_hash'][:16]}  manifest {mhash[:16]}")

    REF, QRY = load_banks(a.out, rows)
    S = load_niqe(a.out, rows, union)
    toolbox_idx = D.toolbox_indices()
    domains = sorted(set(meta["domain"].tolist()))
    grid = {"K": list(ARB.K_GRID), "w": list(ARB.W_GRID), "pooling": list(ARB.POOLING)}
    keys_grid = [(K, w, pl) for pl in grid["pooling"] for K in grid["K"] for w in grid["w"]]
    log(f"grid: {len(keys_grid)} (K, w, pooling) combinations")

    cfgs = ARB.enumerate_configurations(P, Z13, meta, toolbox_idx, domains,
                                        nested=not a.no_nested)
    # K can never exceed the smallest reference pool any configuration offers - the inner folds,
    # which calibrate on eight domains instead of nine.
    pools = []
    for c in cfgs:
        role = meta["split"][c["split"]]
        pools.append(int(((role == "calibration") & (meta["half"] == "calibration")
                          & np.isin(meta["domain"], list(c["train"]))).sum()))
    pool_min = min(pools)
    dropped = [k for k in grid["K"] if k > pool_min]
    if dropped:
        grid["K"] = [k for k in grid["K"] if k <= pool_min]
        keys_grid = [(K, w, pl) for pl in grid["pooling"] for K in grid["K"] for w in grid["w"]]
        log(f"smallest reference pool is {pool_min}; dropped K {dropped} from the grid, "
            f"{len(keys_grid)} combinations remain")
    log(f"{len(cfgs)} configurations "
        f"({sum(1 for c in cfgs if c['kind']=='outer')} outer, "
        f"{sum(1 for c in cfgs if c['kind']=='inner')} inner)")

    inner_score = {}          # (outer, tb, K, w, pooling) -> list of inner family-macro gains
    outer_res = {}            # (t, split) -> evaluate() result
    for n, c in enumerate(cfgs, 1):
        res = evaluate(c, P, S, Z13, meta, toolbox_idx, REF, QRY, grid)
        if res is None:
            continue
        if c["kind"] == "outer":
            outer_res[(c["outer"], c["split"])] = res
        else:
            for tb, b in res["base"].items():
                fam, ph = b["fam"], b["hard"]
                for gk in keys_grid:
                    g = family_macro(fam, res["arms"][gk][tb] - ph)
                    inner_score.setdefault((c["outer"], tb) + gk, []).append(g)
        if n % 25 == 0 or n == len(cfgs):
            log(f"  {n}/{len(cfgs)} configurations")

    # ---- nested selection, one per (outer fold, toolbox) -----------------------------------
    chosen, sel_rows = {}, []
    for t in domains:
        for tb in toolbox_idx:
            if a.no_nested:
                chosen[(t, tb)] = (ARB.K_APRIORI, ARB.W_APRIORI, ARB.POOLING_APRIORI)
                continue
            best, best_v = None, -np.inf
            for gk in keys_grid:
                v = float(np.mean(inner_score[(t, tb) + gk]))
                if v > best_v:
                    best, best_v = gk, v
            chosen[(t, tb)] = best
            sel_rows.append(dict(outer_fold=t, toolbox=tb, K=best[0], w=best[1], pooling=best[2],
                                 inner_gain_db=best_v, n_inner=len(inner_score[(t, tb) + best])))
    SEL = pd.DataFrame(sel_rows)
    if len(SEL):
        edge = SEL[(SEL.K == min(ARB.K_GRID)) | (SEL.K == max(ARB.K_GRID))]
        if len(edge):
            log(f"WARNING: {len(edge)}/{len(SEL)} folds selected K at the edge of the grid "
                f"({sorted(set(edge.K))}). The grid is binding the selection - widen K_GRID and "
                "re-run the analysis stage (the banks do not change, so it costs minutes).")
        SEL.to_csv(os.path.join(arb, "nested_selection.csv"), index=False)
        log("nested selection\n" + SEL.groupby(["toolbox", "K", "w", "pooling"])
            .size().to_string())

    # ---- outer evaluation ------------------------------------------------------------------
    records, curve_rows = {}, []
    k_ap = ARB.K_APRIORI if ARB.K_APRIORI in grid["K"] else max(grid["K"])
    if k_ap != ARB.K_APRIORI:
        log(f"the a-priori K={ARB.K_APRIORI} does not fit this reference pool; using {k_ap}")
    apriori = (k_ap, ARB.W_APRIORI, ARB.POOLING_APRIORI)
    for split in D.SPLIT_ORDER:
        for tb in toolbox_idx:
            per_dom = []
            for t in domains:
                res = outer_res[(t, split)]
                b = res["base"][tb]
                sel = res["arms"][chosen[(t, tb)]][tb]
                ap_ = res["arms"][apriori][tb]
                cols = [b["hard"], b["niqe"], sel, ap_, b["oracle_profile"], b["pair"], b["glob"]]
                blk = np.stack([b["fam"]] + [c - b["fixed"] for c in cols], axis=1)
                per_dom.append(blk)
                for gk in keys_grid:
                    curve_rows.append(dict(split=split, toolbox=tb, domain=t, K=gk[0], w=gk[1],
                                           pooling=gk[2],
                                           gain_over_hard=family_macro(
                                               b["fam"], res["arms"][gk][tb] - b["hard"])))
            records[(split, tb)] = per_dom
    CURVE = pd.DataFrame(curve_rows)
    CURVE.to_csv(os.path.join(arb, "k_curve_outer.csv"), index=False)

    boot = bootstrap(records, a.n_boot, ARB.BOOTSTRAP_SEED, len(ARM_COLS))

    # ---- tables ----------------------------------------------------------------------------
    main_rows = []
    for (split, tb), r in boot.items():
        pt, dr = r["point"], r["draws"]
        i_n = ARM_COLS.index("anchored_residual_nested")
        i_q = ARM_COLS.index("anchored_niqe")
        i_h = ARM_COLS.index("hard")
        prim = dr[:, i_n] - dr[:, i_q]
        row = dict(split=split, toolbox=tb,
                   primary_residual_minus_niqe=pt[i_n] - pt[i_q],
                   primary_lo=float(np.percentile(prim, 2.5)),
                   primary_hi=float(np.percentile(prim, 97.5)))
        for k, arm in enumerate(ARM_COLS):
            row[f"{arm}_db"] = pt[k]
            row[f"{arm}_lo"] = float(np.percentile(dr[:, k], 2.5))
            row[f"{arm}_hi"] = float(np.percentile(dr[:, k], 97.5))
            if arm.startswith("anchored"):
                d = dr[:, k] - dr[:, i_h]
                row[f"{arm}_over_hard_db"] = pt[k] - pt[i_h]
                row[f"{arm}_over_hard_lo"] = float(np.percentile(d, 2.5))
                row[f"{arm}_over_hard_hi"] = float(np.percentile(d, 97.5))
        i_p = ARM_COLS.index("pair_oracle")
        head = pt[i_p] - pt[i_h]
        head_draws = dr[:, i_p] - dr[:, i_h]
        row["pair_oracle_headroom_db"] = head
        row["pair_oracle_headroom_lo"], row["pair_oracle_headroom_hi"] = \
            float(np.percentile(head_draws, 2.5)), float(np.percentile(head_draws, 97.5))
        for arm in ("anchored_niqe", "anchored_residual_nested", "anchored_residual_k135",
                    "anchored_residual_oracle_profile"):
            k = ARM_COLS.index(arm)
            row[f"{arm}_efficiency"] = (pt[k] - pt[i_h]) / head if head > 1e-9 else np.nan
            elo, ehi = ratio_ci(dr[:, k] - dr[:, i_h], head_draws)
            row[f"{arm}_efficiency_lo"], row[f"{arm}_efficiency_hi"] = elo, ehi
        main_rows.append(row)
    MT = pd.DataFrame(main_rows)
    MT.to_csv(os.path.join(arb, "arbiter_main_table.csv"), index=False)

    fam_rows = []
    for (split, tb), per_dom in records.items():
        blk = np.concatenate(per_dom)
        b = boot[(split, tb)]
        i_h = ARM_COLS.index("hard"); i_q = ARM_COLS.index("anchored_niqe")
        i_n = ARM_COLS.index("anchored_residual_nested")
        for fi, fam in enumerate(D.FAMILY_ORDER):
            m = blk[:, 0] == fi
            if not m.any():
                continue
            d = dict(split=split, toolbox=tb, family=fam, n=int(m.sum()))
            for k, arm in enumerate(ARM_COLS):
                d[f"{arm}_db"] = float(b["fam_point"][fi, k])
                dk = b["fam_draws"][:, fi, k]
                d[f"{arm}_lo"] = float(np.percentile(dk, 2.5))
                d[f"{arm}_hi"] = float(np.percentile(dk, 97.5))
                if arm.startswith("anchored"):
                    dd = b["fam_draws"][:, fi, k] - b["fam_draws"][:, fi, i_h]
                    d[f"{arm}_over_hard_db"] = float(b["fam_point"][fi, k]
                                                     - b["fam_point"][fi, i_h])
                    d[f"{arm}_over_hard_lo"] = float(np.percentile(dd, 2.5))
                    d[f"{arm}_over_hard_hi"] = float(np.percentile(dd, 97.5))
            pr = b["fam_draws"][:, fi, i_n] - b["fam_draws"][:, fi, i_q]
            d["primary_residual_minus_niqe"] = float(b["fam_point"][fi, i_n]
                                                     - b["fam_point"][fi, i_q])
            d["primary_lo"] = float(np.percentile(pr, 2.5))
            d["primary_hi"] = float(np.percentile(pr, 97.5))
            fam_rows.append(d)
    FT = pd.DataFrame(fam_rows)
    FT.to_csv(os.path.join(arb, "arbiter_per_family.csv"), index=False)

    # ---- figures ---------------------------------------------------------------------------
    COL = {"anchored_niqe": "#9a9a9a", "anchored_residual_nested": "#0072B2",
           "anchored_residual_k135": "#009E73", "anchored_residual_oracle_profile": "#CC79A7",
           "pair_oracle": "#333333"}
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.0), sharey=True)
    for ax, split in zip(axes, D.SPLIT_ORDER):
        y = 0; ticks, labels = [], []
        for tb in D.TOOLBOX_ORDER:
            r = MT[(MT.split == split) & (MT.toolbox == tb)].iloc[0]
            for arm in COL:
                v = r[f"{arm}_over_hard_db"] if arm != "pair_oracle" else \
                    r["pair_oracle_db"] - r["hard_db"]
                lo = r.get(f"{arm}_over_hard_lo", np.nan)
                hi = r.get(f"{arm}_over_hard_hi", np.nan)
                ax.errorbar(v, y, xerr=[[v - lo], [hi - v]] if np.isfinite(lo) else None,
                            fmt="o", ms=4, color=COL[arm], ecolor=COL[arm], elinewidth=1.1,
                            capsize=2.2)
                ticks.append(y); labels.append(f"{tb[:4]} · {arm.replace('anchored_', '')}")
                y += 1
            y += .8
        ax.axvline(0, color="#333333", lw=.9)
        ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=6.2)
        ax.invert_yaxis()
        ax.set_xlabel("dB over hard")
        ax.set_title(f"{split} · {D.SPLITS[split]['serves']}", loc="left", fontsize=8.6)
    fig.suptitle("What the second call buys, by arbiter — paired bootstrap over ten domains",
                 x=.008, ha="left", fontsize=9.4)
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(os.path.join(arb, "fig_arbiter_arms.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(arb, "fig_arbiter_arms.pdf"), bbox_inches="tight")
    plt.close(fig)

    g = CURVE[CURVE.w == ARB.W_APRIORI].groupby(["pooling", "K"]).gain_over_hard.agg(["mean", "sem"])
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    for pl, c in zip(ARB.POOLING, ("#0072B2", "#D55E00")):
        s = g.loc[pl]
        ax.errorbar(s.index, s["mean"], yerr=s["sem"], fmt="-o", ms=4, color=c, label=pl,
                    capsize=2.2)
    ax.axhline(0, color="#333333", lw=.9)
    ax.set_xscale("log"); ax.set_xticks(ARB.K_GRID)
    ax.set_xticklabels([str(k) for k in ARB.K_GRID])
    ax.set_xlabel("K (neighbourhood size)"); ax.set_ylabel("dB over hard, family-macro")
    ax.set_title("Robustness in K, on the outer folds\nreported, never used to select — K is chosen "
                 "by the inner loop", loc="left", fontsize=9)
    ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(arb, "fig_k_robustness.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(arb, "fig_k_robustness.pdf"), bbox_inches="tight")
    plt.close(fig)

    # ---- readout ---------------------------------------------------------------------------
    L = ["Residual-consistency arbitration - parametric suite v3, secondary study\n",
         f"protocol {proto['protocol_hash'][:16]}   manifest {mhash[:16]}",
         f"{len(cfgs)} configurations, nested selection over {len(ARB.K_GRID)} K x "
         f"{len(ARB.W_GRID)} w x {len(ARB.POOLING)} pooling, {a.n_boot} bootstrap replicates\n",
         "PRIMARY: anchored_residual_nested - anchored_niqe, family-macro, paired"]
    for tb in D.TOOLBOX_ORDER:
        for split in D.SPLIT_ORDER:
            r = MT[(MT.split == split) & (MT.toolbox == tb)].iloc[0]
            L.append(f"   {tb:11s} {split}  {r.primary_residual_minus_niqe:+7.3f} dB "
                     f"[{r.primary_lo:+.3f}, {r.primary_hi:+.3f}]")
    L.append("\ndB over hard, with the pair-oracle ceiling and the efficiency of each arbiter")
    L.append(f"   {'':11s} {'':3s} {'niqe':>16s} {'residual':>16s} {'k135':>16s} "
             f"{'oracle prof':>16s} {'ceiling':>9s}")
    for tb in D.TOOLBOX_ORDER:
        for split in D.SPLIT_ORDER:
            r = MT[(MT.split == split) & (MT.toolbox == tb)].iloc[0]
            f_ = lambda a_: (f"{r[a_+'_over_hard_db']:+6.3f}({r[a_+'_efficiency']:4.0%})")
            # the efficiency intervals are in arbiter_main_table.csv, columns *_efficiency_lo/hi
            L.append(f"   {tb:11s} {split:3s} {f_('anchored_niqe'):>16s} "
                     f"{f_('anchored_residual_nested'):>16s} "
                     f"{f_('anchored_residual_k135'):>16s} "
                     f"{f_('anchored_residual_oracle_profile'):>16s} "
                     f"{r.pair_oracle_db - r.hard_db:+9.3f}")
    if len(SEL):
        L.append("\nnested selection, how often each setting was chosen")
        L.append(SEL.groupby(["toolbox", "K", "w", "pooling"]).size().to_string())
    L.append("\nEfficiency intervals (ratio to the pair-oracle headroom, paired draws)")
    for tb in D.TOOLBOX_ORDER:
        for split in D.SPLIT_ORDER:
            r = MT[(MT.split == split) & (MT.toolbox == tb)].iloc[0]
            L.append(f"   {tb:11s} {split}  niqe {r.anchored_niqe_efficiency:5.0%} "
                     f"[{r.anchored_niqe_efficiency_lo:.0%}, {r.anchored_niqe_efficiency_hi:.0%}]"
                     f"   residual {r.anchored_residual_nested_efficiency:5.0%} "
                     f"[{r.anchored_residual_nested_efficiency_lo:.0%}, "
                     f"{r.anchored_residual_nested_efficiency_hi:.0%}]"
                     f"   ceiling {r.pair_oracle_headroom_db:+.3f} dB "
                     f"[{r.pair_oracle_headroom_lo:+.3f}, {r.pair_oracle_headroom_hi:+.3f}]")
    L.append("\nThe K curve in fig_k_robustness is reported for stability only. Every number above "
             "uses the inner-loop selection, which never saw the domain it is applied to.")
    L.append("Diagnostic arms - oracle_profile, pair_oracle, global_oracle - need the clean image "
             "or the true condition and are not deployable.")
    txt = "\n".join(L)
    open(os.path.join(arb, "arbiter_summary.txt"), "w").write(txt + "\n")
    print("\n" + txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
