"""Stage C2 - protocol v2: every anchor, nested selection per anchor, paired intervals. CPU.

    python -m noisefp.b2v3_anchor2_analysis --out outputs/b2v3

Everything is reported as a gain over `hard`, family-macro, with the content domain as the
resampling unit and one shared list of resampled domains across all arms, splits and toolboxes, so
every contrast between arms is paired.

Three anchors are tested at once, so the anchor arms also carry a Bonferroni-adjusted interval
(98.33%). A claim that an anchor beats `hard` should be read off the adjusted interval; the 95%
interval is reported alongside for comparability with v1.

`adaptive_hard2cond` makes exactly the same decisions as `anchor_hard2cond_residual` - when the top
two retrieved conditions agree on a denoiser the arbitration is a no-op - so the two columns are
identical by construction. The adaptive arm's contribution is its COST: the mean number of denoiser
calls, measured here rather than assumed.

`anchor_hard2den_residual` is also adaptive for the same reason: when the router's whole ranking maps
to a single denoiser there is no alternative to call, so that cell costs one call. Its measured mean
call count is reported beside its dB.
"""
from __future__ import annotations
import argparse, json, os

import numpy as np

from noisefp import b2v3_design as D
from noisefp import b2v3_analysis as A
from noisefp import b2v3_arbiter as ARB
from noisefp import b2v3_anchor2 as A2
from noisefp import b2v3_arbiter_analysis as AA

log = AA.log

RESID_ARMS = ("anchor_fixed_residual", "anchor_hard2cond_residual",
              "anchor_hard2den_residual", "three_call_residual",
              "anchor_fixed_residual_v1rule")
ARM_COLS = ["anchor_fixed_residual", "anchor_hard2cond_residual", "adaptive_hard2cond",
            "anchor_hard2den_residual", "three_call_residual",
            "anchor_fixed_niqe", "anchor_hard2den_niqe", "anchor_fixed_residual_v1rule",
            "oracle_fixed", "oracle_hard2cond", "oracle_hard2den", "oracle_triple",
            "global_oracle"]
ORACLE_OF = {"anchor_fixed_residual": "oracle_fixed", "anchor_fixed_niqe": "oracle_fixed",
             "anchor_fixed_residual_v1rule": "oracle_fixed",
             "anchor_hard2cond_residual": "oracle_hard2cond",
             "adaptive_hard2cond": "oracle_hard2cond",
             "anchor_hard2den_residual": "oracle_hard2den",
             "anchor_hard2den_niqe": "oracle_hard2den",
             "three_call_residual": "oracle_triple"}
ANCHOR_ARMS = ("anchor_fixed_residual", "anchor_hard2cond_residual",
               "anchor_hard2den_residual")          # the three the Bonferroni adjustment covers


def load_banks(out_dir, rows):
    """v1's bank and v2's delta, merged. Neither file is rewritten."""
    mhash = D.manifest_hash(rows)
    arb = os.path.join(out_dir, "arbiter")
    key_of = {D.row_key(r): i for i, r in enumerate(rows)}
    ref = np.load(os.path.join(arb, "reference_descriptors.npz"), allow_pickle=True)
    if str(ref["manifest_hash"]) != mhash:
        raise RuntimeError("the reference bank was built against a different manifest")
    ref_row = np.array([key_of[k] for k in ref["keys"]])
    ref_slot = np.full(len(rows), -1, dtype=np.int64)
    ref_slot[ref_row] = np.arange(len(ref_row))

    desc, leak, pair = [], [], {}
    for name in ("query_descriptors.npz", "query_descriptors_v2delta.npz"):
        p = os.path.join(arb, name)
        if not os.path.exists(p):
            raise RuntimeError(f"{p} is missing")
        z = np.load(p, allow_pickle=True)
        if str(z["manifest_hash"]) != mhash:
            raise RuntimeError(f"{name} was built against a different manifest")
        off = sum(len(d) for d in desc)
        for i, (k, c) in enumerate(zip(z["keys"], z["candidate"])):
            pair[(key_of[k], int(c))] = off + i
        desc.append(np.asarray(z["desc"], float)); leak.append(np.asarray(z["leak"], float))
    log(f"query bank: {len(pair):,} pairs merged from v1 and the v2 delta")
    return (dict(desc=np.asarray(ref["desc"], float), leak=np.asarray(ref["leak"], float),
                 slot=ref_slot),
            dict(desc=np.concatenate(desc), leak=np.concatenate(leak), pair=pair))


def evaluate(cfg, P, S, Z13, meta, toolbox_idx, REF, QRY, grid):
    at = A2.anchor_tables(P, Z13, meta, cfg["split"], cfg["train"], cfg["query"], toolbox_idx)
    if at is None:
        return None
    ref_i, qry_i = at["ref_i"], at["qry_i"]
    order = ARB.neighbour_order(Z13, ref_i, qry_i)
    nb_rows = ref_i[order]
    slot = REF["slot"][nb_rows]
    if (slot < 0).any():
        raise RuntimeError("a reference cell is missing from the reference bank")
    RD, RL = REF["desc"], REF["leak"]

    kmax = max(grid["K"])
    sl = slot[:, :kmax]
    cs1 = np.cumsum(RD[sl], axis=1); cs2 = np.cumsum(RD[sl] ** 2, axis=1)
    cl1 = np.cumsum(RL[sl], axis=1); cl2 = np.cumsum(RL[sl] ** 2, axis=1)
    cond_nb = meta["condition"][nb_rows[:, :kmax]]

    def _stats(s_):
        sd = RD[s_].std(0)
        return (RD[s_].mean(0), np.where(sd < 1e-9, 1.0, sd),
                float(RL[s_].mean()), float(max(RL[s_].std(), 1e-3)))

    ref_cond = meta["condition"][ref_i]
    comp = {c: _stats(REF["slot"][ref_i[ref_cond == c]]) for c in sorted(set(ref_cond.tolist()))}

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

    def bank(cands):
        i = np.array([QRY["pair"][(int(q), int(j))] for q, j in zip(qry_i, cands)])
        return QRY["desc"][i], QRY["leak"][i]

    fam_index = {f: i for i, f in enumerate(D.FAMILY_ORDER)}
    fam = np.array([fam_index[f] for f in meta["family"][qry_i]])

    base, blocks = {}, {}
    for tb, T in at["tables"].items():
        h, f_, c2, d2 = T["hard"], T["fixed"], T["hard2_cond"], T["hard2_den"]
        ph, pf = P[qry_i, h], P[qry_i, f_]
        p2c, p2d = P[qry_i, c2], P[qry_i, d2]
        idx = np.asarray(toolbox_idx[tb])
        sh, sf, s2d = S[qry_i, h], S[qry_i, f_], S[qry_i, d2]
        base[tb] = dict(
            fam=fam, hard=ph, consensus=T["consensus"], has_alternative=T["has_alternative"],
            anchor_fixed_niqe=np.where((sf < sh - ARB.TIE_TOL_NIQE), pf, ph),
            anchor_hard2den_niqe=np.where((s2d < sh - ARB.TIE_TOL_NIQE), p2d, ph),
            oracle_fixed=np.maximum(ph, pf), oracle_hard2cond=np.maximum(ph, p2c),
            oracle_hard2den=np.maximum(ph, p2d),
            oracle_triple=np.maximum(np.maximum(ph, pf), p2d),
            global_oracle=P[np.ix_(qry_i, idx)].max(1))
        blocks[tb] = dict(d=dict(zip("hfcd", [bank(h), bank(f_), bank(c2), bank(d2)])),
                          p=dict(h=ph, f=pf, c=p2c, d=p2d))

    arms = {}
    for pooling in grid["pooling"]:
        for K in grid["K"]:
            mu, sd, lm, ls = prof_arrays(K, pooling)
            for tb, B in blocks.items():
                sc = {}
                for k, (dv, lv_) in B["d"].items():
                    sc[k] = (np.sqrt((((dv - mu) / sd) ** 2).sum(1)),
                             np.abs(lv_ - lm) / ls)
                for w in grid["w"]:
                    s = {k: sc[k][0] + w * sc[k][1] for k in sc}
                    p = B["p"]
                    keep = lambda alt, pa: np.where(s[alt] < s["h"] - A2.TIE_TOL, pa, p["h"])
                    tri = np.where(s["f"] < s["d"], p["f"], p["d"])
                    tri_s = np.minimum(s["f"], s["d"])
                    out = {
                        "anchor_fixed_residual": keep("f", p["f"]),
                        "anchor_hard2cond_residual": keep("c", p["c"]),
                        "anchor_hard2den_residual": keep("d", p["d"]),
                        "three_call_residual": np.where(tri_s < s["h"] - A2.TIE_TOL, tri, p["h"]),
                        # v1's convention: the anchor is `fixed` and `hard` must earn the switch
                        "anchor_fixed_residual_v1rule":
                            np.where(s["h"] < s["f"] - A2.TIE_TOL, p["h"], p["f"]),
                    }
                    out["adaptive_hard2cond"] = out["anchor_hard2cond_residual"]
                    arms.setdefault((K, w, pooling), {})[tb] = out
    return {"cfg": cfg, "base": base, "arms": arms}


def main(argv=None):
    ap = argparse.ArgumentParser(description="protocol v2: router-internal anchoring")
    ap.add_argument("--out", default="outputs/b2v3")
    ap.add_argument("--n-boot", type=int, default=A2.N_BOOT)
    a = ap.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt, pandas as pd
    plt.rcParams.update({"savefig.dpi": 300, "font.size": 8, "axes.grid": True, "grid.alpha": .16,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white"})

    arb = os.path.join(a.out, "arbiter")
    rows, P, Z13, meta, union = A.assemble(a.out)
    mhash = D.manifest_hash(rows)
    proto = A2.protocol(mhash)
    ppath = os.path.join(arb, "protocol_v2.json")
    if os.path.exists(ppath):
        if json.load(open(ppath))["protocol_hash"] != proto["protocol_hash"]:
            raise RuntimeError("a frozen v2 protocol with a different hash exists; refusing")
    else:
        json.dump(proto, open(ppath, "w"), indent=2, sort_keys=True)
    log(f"protocol v2 {proto['protocol_hash'][:16]}  manifest {mhash[:16]}")

    REF, QRY = load_banks(a.out, rows)
    S = AA.load_niqe(a.out, rows, union)
    toolbox_idx = D.toolbox_indices()
    domains = sorted(set(meta["domain"].tolist()))
    grid = {"K": list(A2.K_GRID), "w": list(A2.W_GRID), "pooling": list(A2.POOLING)}
    cfgs = ARB.enumerate_configurations(P, Z13, meta, toolbox_idx, domains, nested=True)

    pools = []
    for c in cfgs:
        role = meta["split"][c["split"]]
        pools.append(int(((role == "calibration") & (meta["half"] == "calibration")
                          & np.isin(meta["domain"], list(c["train"]))).sum()))
    dropped = [k for k in grid["K"] if k > min(pools)]
    if dropped:
        grid["K"] = [k for k in grid["K"] if k <= min(pools)]
        log(f"smallest reference pool is {min(pools)}; dropped K {dropped}")
    keys_grid = [(K, w, pl) for pl in grid["pooling"] for K in grid["K"] for w in grid["w"]]
    log(f"{len(cfgs)} configurations, {len(keys_grid)} (K, w, pooling) combinations")

    inner, outer_res = {}, {}
    for n, c in enumerate(cfgs, 1):
        res = evaluate(c, P, S, Z13, meta, toolbox_idx, REF, QRY, grid)
        if res is None:
            continue
        if c["kind"] == "outer":
            outer_res[(c["outer"], c["split"])] = res
        else:
            for tb, b in res["base"].items():
                for gk in keys_grid:
                    for arm in RESID_ARMS:
                        g = AA.family_macro(b["fam"], res["arms"][gk][tb][arm] - b["hard"])
                        inner.setdefault((c["outer"], tb, arm) + gk, []).append(g)
        if n % 25 == 0 or n == len(cfgs):
            log(f"  {n}/{len(cfgs)} configurations")

    chosen, sel_rows = {}, []
    for t in domains:
        for tb in toolbox_idx:
            for arm in RESID_ARMS:
                best, best_v = None, -np.inf
                for gk in keys_grid:
                    v = float(np.mean(inner[(t, tb, arm) + gk]))
                    if v > best_v:
                        best, best_v = gk, v
                chosen[(t, tb, arm)] = best
                sel_rows.append(dict(outer_fold=t, toolbox=tb, arm=arm, K=best[0], w=best[1],
                                     pooling=best[2], inner_gain_db=best_v))
    SEL = pd.DataFrame(sel_rows)
    SEL.to_csv(os.path.join(arb, "v2_nested_selection.csv"), index=False)
    edge = SEL[(SEL.K == min(grid["K"])) | (SEL.K == max(grid["K"]))]
    if len(edge):
        log(f"WARNING: {len(edge)}/{len(SEL)} selections sit at a K-grid edge "
            f"({sorted(set(edge.K))}); widen K_GRID and re-run this stage only")
    log("nested selection\n" + SEL.groupby(["arm", "K", "w", "pooling"]).size().to_string())

    records, calls = {}, {}
    for split in D.SPLIT_ORDER:
        for tb in toolbox_idx:
            per_dom, cons, alt = [], [], []
            for t in domains:
                res = outer_res[(t, split)]
                b = res["base"][tb]
                cols = []
                for arm in ARM_COLS:
                    if arm in RESID_ARMS:
                        cols.append(res["arms"][chosen[(t, tb, arm)]][tb][arm])
                    elif arm == "adaptive_hard2cond":
                        key = "anchor_hard2cond_residual"
                        cols.append(res["arms"][chosen[(t, tb, key)]][tb][arm])
                    else:
                        cols.append(b[arm])
                per_dom.append(np.stack([b["fam"]] + [c - b["hard"] for c in cols], axis=1))
                cons.append(float(b["consensus"].mean()))
                alt.append(float(b["has_alternative"].mean()))
            records[(split, tb)] = per_dom
            calls[(split, tb)] = (2.0 - float(np.mean(cons)), 1.0 + float(np.mean(alt)))
    boot = AA.bootstrap(records, a.n_boot, A2.BOOTSTRAP_SEED, len(ARM_COLS))

    BONF = 100 * (0.05 / len(A2.ANCHORS)) / 2          # 0.833 -> 98.33% two-sided
    main_rows = []
    for (split, tb), r in boot.items():
        pt, dr = r["point"], r["draws"]
        row = dict(split=split, toolbox=tb,
                   adaptive_mean_calls=calls[(split, tb)][0],
                   hard2den_mean_calls=calls[(split, tb)][1])
        for k, arm in enumerate(ARM_COLS):
            row[f"{arm}_db"] = pt[k]
            row[f"{arm}_lo"] = float(np.percentile(dr[:, k], 2.5))
            row[f"{arm}_hi"] = float(np.percentile(dr[:, k], 97.5))
            if arm in ANCHOR_ARMS:
                row[f"{arm}_bonf_lo"] = float(np.percentile(dr[:, k], BONF))
                row[f"{arm}_bonf_hi"] = float(np.percentile(dr[:, k], 100 - BONF))
            if arm in ORACLE_OF:
                o = ARM_COLS.index(ORACLE_OF[arm])
                row[f"{arm}_efficiency"] = pt[k] / pt[o] if abs(pt[o]) > 1e-9 else np.nan
                lo, hi = AA.ratio_ci(dr[:, k], dr[:, o])
                row[f"{arm}_efficiency_lo"], row[f"{arm}_efficiency_hi"] = lo, hi
        for x, y in (("anchor_hard2den_residual", "anchor_fixed_residual"),
                     ("anchor_hard2cond_residual", "anchor_fixed_residual"),
                     ("three_call_residual", "anchor_hard2den_residual"),
                     ("anchor_fixed_residual", "anchor_fixed_niqe")):
            d = dr[:, ARM_COLS.index(x)] - dr[:, ARM_COLS.index(y)]
            row[f"{x}_minus_{y}"] = pt[ARM_COLS.index(x)] - pt[ARM_COLS.index(y)]
            row[f"{x}_minus_{y}_lo"] = float(np.percentile(d, 2.5))
            row[f"{x}_minus_{y}_hi"] = float(np.percentile(d, 97.5))
        main_rows.append(row)
    T = pd.DataFrame(main_rows)
    T.to_csv(os.path.join(arb, "v2_main_table.csv"), index=False)

    fam_rows = []
    for (split, tb), r in boot.items():
        for fi, f in enumerate(D.FAMILY_ORDER):
            row = dict(split=split, toolbox=tb, family=f)
            for k, arm in enumerate(ARM_COLS):
                row[f"{arm}_db"] = r["fam_point"][fi, k]
                row[f"{arm}_lo"] = float(np.percentile(r["fam_draws"][:, fi, k], 2.5))
                row[f"{arm}_hi"] = float(np.percentile(r["fam_draws"][:, fi, k], 97.5))
            fam_rows.append(row)
    pd.DataFrame(fam_rows).to_csv(os.path.join(arb, "v2_per_family.csv"), index=False)

    show = ["anchor_fixed_residual", "anchor_hard2cond_residual", "anchor_hard2den_residual",
            "three_call_residual", "anchor_fixed_niqe", "oracle_hard2den", "oracle_triple"]
    fig, axes = plt.subplots(3, 3, figsize=(11, 8), sharex=True)
    for i, split in enumerate(D.SPLIT_ORDER):
        for j, tb in enumerate(toolbox_idx):
            ax = axes[i, j]
            r = T[(T.split == split) & (T.toolbox == tb)].iloc[0]
            y = np.arange(len(show))
            v = [r[f"{s}_db"] for s in show]
            lo = [r[f"{s}_db"] - r[f"{s}_lo"] for s in show]
            hi = [r[f"{s}_hi"] - r[f"{s}_db"] for s in show]
            ax.errorbar(v, y, xerr=[lo, hi], fmt="o", ms=3, lw=1, capsize=2)
            ax.axvline(0, color="k", lw=.8)
            ax.set_yticks(y); ax.set_yticklabels(show if j == 0 else [], fontsize=6)
            ax.set_title(f"{split}  {tb}", fontsize=8)
            if i == 2:
                ax.set_xlabel("dB over hard")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(arb, f"fig_v2_anchors.{ext}"), bbox_inches="tight")
    plt.close(fig)

    L = ["Router-internal anchoring - parametric suite v3, protocol v2", "",
         f"protocol {proto['protocol_hash'][:16]}   manifest {mhash[:16]}",
         f"{len(cfgs)} configurations, nested per anchor over {len(grid['K'])} K x "
         f"{len(A2.W_GRID)} w x {len(A2.POOLING)} pooling, {a.n_boot} bootstrap replicates", "",
         "All numbers are dB over `hard`, family-macro, paired over the ten content domains.",
         "Anchor arms carry a Bonferroni-adjusted interval (98.33%) because three anchors are",
         "tested together; read a claim off that one.", "",
         f"{'split':5s}{'toolbox':11s}{'fixed':>22s}{'hard2_cond':>22s}{'hard2_den':>22s}"
         f"{'3-call':>18s}"]
    for split in D.SPLIT_ORDER:
        for tb in toolbox_idx:
            r = T[(T.split == split) & (T.toolbox == tb)].iloc[0]
            s = f"{split:5s}{tb:11s}"
            for arm in ("anchor_fixed_residual", "anchor_hard2cond_residual",
                        "anchor_hard2den_residual"):
                s += (f"  {r[f'{arm}_db']:+7.3f}[{r[f'{arm}_bonf_lo']:+6.3f},"
                      f"{r[f'{arm}_bonf_hi']:+6.3f}]")
            s += f"  {r['three_call_residual_db']:+7.3f}"
            L.append(s)
    L += ["", "anchor contrasts, paired, 95%"]
    for split in D.SPLIT_ORDER:
        for tb in toolbox_idx:
            r = T[(T.split == split) & (T.toolbox == tb)].iloc[0]
            k = "anchor_hard2den_residual_minus_anchor_fixed_residual"
            L.append(f"   {split} {tb:11s} hard2_den - fixed  {r[k]:+7.3f} "
                     f"[{r[k+'_lo']:+7.3f}, {r[k+'_hi']:+7.3f}]")
    L += ["", "cost of the adaptive arm (mean denoiser calls; 1 would be pure routing, 2 a flat "
              "two-call arm)"]
    for split in D.SPLIT_ORDER:
        for tb in toolbox_idx:
            r = T[(T.split == split) & (T.toolbox == tb)].iloc[0]
            L.append(f"   {split} {tb:11s} adaptive {r['adaptive_mean_calls']:.2f} calls for "
                     f"{r['adaptive_hard2cond_db']:+.3f} dB   |   hard2_den "
                     f"{r['hard2den_mean_calls']:.2f} calls for "
                     f"{r['anchor_hard2den_residual_db']:+.3f} dB")
    L += ["", "`adaptive_hard2cond` makes the same decisions as `anchor_hard2cond_residual` by "
              "construction; only its cost differs.",
          "Oracle arms are diagnostic: they need the clean image and are not deployable.",
          "`anchor_fixed_residual_v1rule` replicates protocol v1's convention and should reproduce "
          "the v1 number."]
    open(os.path.join(arb, "v2_summary.txt"), "w").write("\n".join(L) + "\n")
    log("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
