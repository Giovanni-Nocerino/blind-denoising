"""Parametric suite v3 - the analysis. CPU, seconds, once the cells and descriptors exist.

    python -m noisefp.b2v3_analysis --out outputs/b2v3

Endpoints, declared in the protocol and not chosen here:

    E1  interpolation      S1: calibration levels {1,3,5}, test levels {2,4}
    E2  extrapolation      S2: calibrate {1,2,3}, test {4,5,6}   and its mirror S3
    E3  the cost of coverage   gain(S1) - 0.5 * [gain(S2) + gain(S3)]      <- PRIMARY
    E4  agreement with the discrete suite, which follows from having an internal calibration panel

METHOD, fixed by the protocol and not negotiable inside this script:
  * the policy is Z13 `hard` and only that - one denoising call, nearest individual calibration
    reference, that reference's calibration-best candidate. No anchored arm, no NIQE, no hybrid.
    NIQE is present in the cells and is never read here.
  * references are the calibration-HALF photographs of the calibration LEVELS of the split, on the
    nine training domains of the fold; queries are the test-half photographs of the test levels on
    the held-out domain. No photograph identity is ever on both sides.
  * `calibration-best` is estimated per (family, level) on 9 domains x 15 photographs = 135 cells;
    `fixed` is the single candidate with the best mean PSNR over the whole calibration panel, same
    estimate. Both are re-estimated per fold. Nothing from the discrete suite enters.

STATISTICS:
  * the unit of resampling is the CONTENT DOMAIN. Ten domains, paired bootstrap, 2000 replicates,
    the same resampled domain list applied to every arm so between-arm differences are paired.
    Photographs inside a domain are not independent draws and are never the resampling unit.
  * aggregation is family-macro: each of the ten families contributes equally. The design is
    balanced, so macro and micro coincide up to rounding; both are reported once and the agreement
    is printed.
  * three splits x three toolboxes is nine numbers. E3 is the single primary endpoint and
    everything else is descriptive.
"""
from __future__ import annotations
import argparse, json, os, pickle

import numpy as np

from noisefp import b2v3_design as D

BLUE, VERM, GREEN, PURPLE = "#0072B2", "#D55E00", "#009E73", "#CC79A7"
GREY, INK = "#9a9a9a", "#333333"
STYLE = {"Operators": (BLUE, "o"), "Specialists": (VERM, "s"),
         "Hybrid": (GREEN, "^"), "Pretrained": (PURPLE, "D")}
TOL = 1e-9


# ------------------------------------------------------------------ assembly
def assemble(out_dir, scale="none"):
    """(rows, P, Z13, meta) - every join on explicit keys, with a cardinality assertion."""
    from noisefp.z17 import REPRESENTATIONS, NAMES, scale_correct
    rows = D.load_manifest(out_dir)
    union, _ = D.union_candidates()
    key_of = {D.row_key(r): i for i, r in enumerate(rows)}
    if len(key_of) != len(rows):
        raise RuntimeError("manifest row keys are not unique")

    P = np.full((len(rows), len(union)), np.nan)
    seen = np.zeros(len(rows), dtype=bool)
    groups = {}
    for r in rows:
        groups.setdefault((int(r["level"]), r["family"], r["domain_name"]), []).append(r)
    for (level, family, domain), sub in groups.items():
        path = os.path.join(out_dir, "cells", f"L{level}_{family}_{domain}.pkl")
        if not os.path.exists(path):
            raise FileNotFoundError(f"missing cell {path}; the analysis refuses partial coverage")
        with open(path, "rb") as fh:
            z = pickle.load(fh)
        if list(z["candidate_ids"]) != list(union):
            raise RuntimeError(f"{path}: candidate order differs from the union; the candidate map "
                               "is by name and this file cannot be joined positionally")
        if z["protocol_hash"] != rows[0]["protocol_hash"]:
            raise RuntimeError(f"{path}: protocol hash differs from the frozen manifest")
        block = np.asarray(z["psnr"], dtype=float)
        keys = list(z["row_keys"])
        if len(keys) != block.shape[0] or block.shape[1] != len(union):
            raise RuntimeError(f"{path}: psnr block {block.shape} does not match its own key list")
        for k, prow in zip(keys, block):
            if k not in key_of:
                raise RuntimeError(f"{path}: row key {k} is not in the frozen manifest")
            i = key_of[k]
            if seen[i]:
                raise RuntimeError(f"row key {k} appears in more than one cell file")
            P[i] = prow
            seen[i] = True
    if not seen.all():
        raise RuntimeError(f"{int((~seen).sum())} manifest rows have no PSNR; coverage must be 100%")
    if not np.isfinite(P).all():
        raise RuntimeError("the assembled PSNR tensor contains non-finite values")

    z = np.load(os.path.join(out_dir, "z13.npz"), allow_pickle=True)
    zkeys = list(z["keys"])
    if zkeys != [D.row_key(r) for r in rows]:
        raise RuntimeError("the descriptor tensor's key axis is not the manifest's row key axis")
    if str(z["manifest_hash"]) != D.manifest_hash(rows):
        raise RuntimeError("the descriptor tensor was computed against a different manifest")
    idx = REPRESENTATIONS["Z13"]
    if len(idx) != 13:
        raise RuntimeError("the policy under test is Z13")
    Z13 = scale_correct(np.asarray(z["Z"], dtype=float)[:, idx], [NAMES[i] for i in idx], scale)

    meta = {
        "domain": np.array([int(r["domain"]) for r in rows]),
        "domain_name": np.array([r["domain_name"] for r in rows]),
        "family": np.array([r["family"] for r in rows]),
        "level": np.array([int(r["level"]) for r in rows]),
        "condition": np.array([r["condition_id"] for r in rows]),
        "half": np.array([r["image_half"] for r in rows]),
        "split": {s: np.array([r[f"split_{s}"] for r in rows]) for s in D.SPLIT_ORDER},
    }
    return rows, P, Z13, meta, union


# ------------------------------------------------------------------ the router
def nearest_reference(Z13, ref_i, query_i):
    """Index into `ref_i` of the nearest individual calibration reference of every query.

    Standardisation is fitted on the references of this fold only. Distance is the standardized
    Euclidean distance of the frozen hard router.
    """
    R = Z13[ref_i]
    mu, sd = R.mean(0), R.std(0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    R = (R - mu) / sd
    Q = (Z13[query_i] - mu) / sd
    rr = (R ** 2).sum(1)
    out = np.empty(len(Q), dtype=int)
    for i in range(0, len(Q), 512):
        q = Q[i:i + 512]
        d = (q ** 2).sum(1)[:, None] - 2 * q @ R.T + rr[None]
        out[i:i + 512] = d.argmin(1)
    return out


def run_split(P, Z13, meta, split, toolbox_idx, verbose=True):
    """Per-domain query records for one split and every toolbox.

    Returns {toolbox: [per-domain array of (family index, gain, headroom, fixed, routed, oracle)]}
    plus the estimation counts the protocol asks to be printed.
    """
    role = meta["split"][split]
    fams = list(D.FAMILY_ORDER)
    fam_index = {f: i for i, f in enumerate(fams)}
    domains = sorted(set(meta["domain"].tolist()))

    is_ref = (role == "calibration") & (meta["half"] == "calibration")
    is_qry = (role == "test") & (meta["half"] == "test")
    if not is_ref.any() or not is_qry.any():
        raise RuntimeError(f"{split}: empty reference or query side")

    out = {tb: [] for tb in toolbox_idx}
    counts = {"calibration_cells_per_condition": set(), "query_cells_per_condition_fold": set(),
              "references_per_fold": set(), "queries_per_fold": set()}

    for t in domains:
        ref_i = np.flatnonzero(is_ref & (meta["domain"] != t))
        qry_i = np.flatnonzero(is_qry & (meta["domain"] == t))
        counts["references_per_fold"].add(len(ref_i))
        counts["queries_per_fold"].add(len(qry_i))
        ref_cond = meta["condition"][ref_i]
        nn = nearest_reference(Z13, ref_i, qry_i)
        retrieved = ref_cond[nn]

        for tb, idx in toolbox_idx.items():
            Pc = P[:, idx]
            best_of = {}
            for c in sorted(set(ref_cond.tolist())):
                m = ref_i[ref_cond == c]
                counts["calibration_cells_per_condition"].add(len(m))
                best_of[c] = int(Pc[m].mean(0).argmax())
            fixed = int(Pc[ref_i].mean(0).argmax())
            routed = np.array([best_of[c] for c in retrieved])
            block = Pc[qry_i]
            p_fixed = block[:, fixed]
            p_routed = block[np.arange(len(qry_i)), routed]
            p_oracle = block.max(1)
            fam = np.array([fam_index[f] for f in meta["family"][qry_i]])
            out[tb].append(np.stack([fam, p_routed - p_fixed, p_oracle - p_fixed,
                                     p_fixed, p_routed, p_oracle], axis=1))
        for c in sorted(set(meta["condition"][qry_i].tolist())):
            counts["query_cells_per_condition_fold"].add(int((meta["condition"][qry_i] == c).sum()))

    if verbose:
        print(f"  {split}: references/fold {sorted(counts['references_per_fold'])}, "
              f"queries/fold {sorted(counts['queries_per_fold'])}, "
              f"calibration cells behind each calibration-best "
              f"{sorted(counts['calibration_cells_per_condition'])}, "
              f"query cells per condition per fold "
              f"{sorted(counts['query_cells_per_condition_fold'])}", flush=True)
    return out, counts


# ------------------------------------------------------------------ aggregation and bootstrap
def macro_micro(per_dom, col=1, families=None):
    """(micro, family-macro) over a list of per-domain record blocks."""
    A = np.concatenate(per_dom)
    micro = float(A[:, col].mean())
    fams = np.unique(A[:, 0]).astype(int) if families is None else families
    macro = float(np.mean([A[A[:, 0] == f, col].mean() for f in fams]))
    return micro, macro


def per_family_macro(per_dom, col=1, n_fam=10):
    A = np.concatenate(per_dom)
    return np.array([A[A[:, 0] == f, col].mean() if (A[:, 0] == f).any() else np.nan
                     for f in range(n_fam)])


def _sufficient(per_dom, n_fam=10):
    """Per-domain, per-family sums and counts of gain and headroom.

    A family-macro over any resampled domain list is a ratio of sums of these, so the bootstrap
    never re-touches the rows. It is the same estimator, computed once.
    """
    n_dom = len(per_dom)
    sg = np.zeros((n_dom, n_fam)); sh = np.zeros((n_dom, n_fam)); c = np.zeros((n_dom, n_fam))
    for d, A in enumerate(per_dom):
        fam = A[:, 0].astype(int)
        np.add.at(sg[d], fam, A[:, 1])
        np.add.at(sh[d], fam, A[:, 2])
        np.add.at(c[d], fam, 1.0)
    if (c.sum(0) == 0).any():
        raise RuntimeError("a family has no query in any domain; the design is not balanced")
    return sg, sh, c


def bootstrap(arms, n_boot=D.N_BOOT, seed=D.BOOTSTRAP_SEED, n_fam=10):
    """Paired domain bootstrap.

    `arms` maps a label to a list of ten per-domain record blocks. Every arm is evaluated on the
    SAME resampled domain list in every replicate, so differences between arms are paired and E3
    carries its own interval rather than a difference of two independent intervals.
    """
    labels = list(arms)
    n_dom = len(arms[labels[0]])
    for k in labels:
        if len(arms[k]) != n_dom:
            raise RuntimeError(f"{k}: {len(arms[k])} domains, expected {n_dom}")
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, n_dom, size=(n_boot, n_dom))
    draws = {}
    for k in labels:
        sg, sh, c = _sufficient(arms[k], n_fam)
        # (n_boot, n_fam): sums over the resampled domain list
        G = sg[picks].sum(1); H = sh[picks].sum(1); C = c[picks].sum(1)
        per_family = G / C
        draws[k] = {"gain_macro": per_family.mean(1),
                    "headroom_macro": (H / C).mean(1),
                    "gain_micro": G.sum(1) / C.sum(1),
                    "per_family": per_family}
    return draws


def ci(v, lo=2.5, hi=97.5):
    return float(np.percentile(v, lo)), float(np.percentile(v, hi))


# ------------------------------------------------------------------ integrity
def integrity(P, records, toolbox_idx, min_headroom):
    """Gates that ABORT the run, not warnings."""
    problems = []
    for (split, tb), per_dom in records.items():
        A = np.concatenate(per_dom)
        for f in range(len(D.FAMILY_ORDER)):
            m = A[:, 0] == f
            if not m.any():
                continue
            H, G = A[m, 2].mean(), A[m, 1].mean()
            if H < -1e-6:
                problems.append(f"{split}/{tb}/{D.FAMILY_ORDER[f]}: negative headroom {H:+.6f}")
            if G > H + 1e-6:
                problems.append(f"{split}/{tb}/{D.FAMILY_ORDER[f]}: gain {G:+.6f} exceeds "
                                f"headroom {H:+.6f}")
        # the per-row identities the protocol asks to be recomputed rather than trusted
        if np.any(A[:, 5] + 1e-9 < A[:, 4]):
            problems.append(f"{split}/{tb}: a routed PSNR exceeds the per-row oracle")
        if np.any(A[:, 5] + 1e-9 < A[:, 3]):
            problems.append(f"{split}/{tb}: a fixed PSNR exceeds the per-row oracle")
        if np.abs((A[:, 4] - A[:, 3]) - A[:, 1]).max() > 1e-9:
            problems.append(f"{split}/{tb}: recorded gain is not routed - fixed")
        if np.abs((A[:, 5] - A[:, 3]) - A[:, 2]).max() > 1e-9:
            problems.append(f"{split}/{tb}: recorded headroom is not oracle - fixed")
    return problems


def verify_cells_against_assembly(out_dir, rows, P, union, sample=40, seed=0):
    """Re-read cell files and assert the assembled PSNR rows are byte-identical to the source."""
    key_of = {D.row_key(r): i for i, r in enumerate(rows)}
    files = sorted(f for f in os.listdir(os.path.join(out_dir, "cells")) if f.endswith(".pkl"))
    rng = np.random.default_rng(seed)
    pick = [files[i] for i in rng.choice(len(files), size=min(sample, len(files)), replace=False)]
    n = 0
    for f in pick:
        with open(os.path.join(out_dir, "cells", f), "rb") as fh:
            z = pickle.load(fh)
        if list(z["candidate_ids"]) != list(union):
            raise RuntimeError(f"{f}: candidate order differs from the union")
        for k, prow in zip(z["row_keys"], np.asarray(z["psnr"], dtype=float)):
            if not np.array_equal(P[key_of[k]], prow):
                raise RuntimeError(f"{f}: assembled PSNR row for {k} is not the stored one")
            n += 1
    return len(pick), n


# ------------------------------------------------------------------ figures
def fig_splits(summary, path_stem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.4), width_ratios=[2.05, 1])
    ylab, y = [], []
    k = 0
    for tb in D.TOOLBOX_ORDER:
        for s in D.SPLIT_ORDER:
            r = summary[(s, tb)]
            col = STYLE[tb][0]
            ax.errorbar(r["gain_macro"], k,
                        xerr=[[r["gain_macro"] - r["gain_lo"]], [r["gain_hi"] - r["gain_macro"]]],
                        fmt=STYLE[tb][1], color=col, ecolor=col, elinewidth=1.2, capsize=2.6,
                        markersize=5.5, markeredgecolor="white", markeredgewidth=.6)
            ylab.append(f"{tb} · {s}")
            y.append(k)
            k += 1
        k += .6
    ax.axvline(0, color=INK, lw=.9)
    ax.set_yticks(y)
    ax.set_yticklabels(ylab, fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlabel("family-macro gain over fixed (dB)")
    ax.set_title("Realised routing gain by split\nZ13 hard · paired bootstrap over ten content "
                 "domains", loc="left", fontsize=9, pad=8)

    for i, tb in enumerate(D.TOOLBOX_ORDER):
        e = summary[("E3", tb)]
        ax2.errorbar(e["gain_macro"], i,
                     xerr=[[e["gain_macro"] - e["gain_lo"]], [e["gain_hi"] - e["gain_macro"]]],
                     fmt=STYLE[tb][1], color=STYLE[tb][0], ecolor=STYLE[tb][0], elinewidth=1.2,
                     capsize=2.6, markersize=5.5, markeredgecolor="white", markeredgewidth=.6)
    ax2.axvline(0, color=INK, lw=.9)
    ax2.set_yticks(range(len(D.TOOLBOX_ORDER)))
    ax2.set_yticklabels(D.TOOLBOX_ORDER, fontsize=7.6)
    ax2.invert_yaxis()
    ax2.set_xlabel("dB lost moving from S1 to extrapolation")
    ax2.set_title("E3 — the cost of coverage\nPRIMARY endpoint · paired contrast",
                  loc="left", fontsize=9, pad=8)
    fig.tight_layout()
    fig.savefig(path_stem + ".pdf")
    fig.savefig(path_stem + ".png", dpi=300)
    plt.close(fig)


def fig_headroom(T, path_stem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    S = T[T.is_primitive]
    hi = float(S.oracle_headroom_db.max()) * 1.10
    lo = min(-0.4, float(S.hard_gain_db.min()) - .5)
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.3), sharex=True, sharey=True)
    for ax, split in zip(axes, D.SPLIT_ORDER):
        s_all = S[S.split == split]
        for frac, lab in ((.25, "25%"), (.5, "50%"), (.75, "75%")):
            ax.plot([0, hi], [0, frac * hi], color=GREY, lw=.7, alpha=.45, zorder=1)
            ax.text(hi * .995, frac * hi * .995, lab, fontsize=6.0, color="#8a8a8a",
                    ha="right", va="bottom")
        ax.plot([0, hi], [0, hi], color=GREY, lw=1.1, ls=(0, (4, 3)), zorder=1)
        ax.axhline(0, color=INK, lw=.9, zorder=2)
        for tb in D.TOOLBOX_ORDER:
            col, mk = STYLE[tb]
            s = s_all[s_all.toolbox == tb]
            ax.scatter(s.oracle_headroom_db, s.hard_gain_db, s=34, marker=mk, facecolor=col,
                       edgecolor="white", linewidth=.6, zorder=4,
                       label=tb if split == D.SPLIT_ORDER[0] else None)
            for _, r in s.iterrows():
                missed = r.oracle_headroom_db > 1.5 and (
                    r.hard_gain_db <= 0 or r.hard_gain_db < .5 * r.oracle_headroom_db)
                if r.family in ("impulse", "banding") or missed:
                    left = tb in ("Hybrid", "Pretrained")
                    ax.annotate(r.family, (r.oracle_headroom_db, r.hard_gain_db),
                                textcoords="offset points",
                                xytext=(-8 if left else 8,
                                        7 if r.hard_gain_db > .8 * r.oracle_headroom_db else -10),
                                ha="right" if left else "left", fontsize=6.2,
                                color="#c0392b" if missed else "#555555",
                                fontweight="bold" if missed else "normal")
        ax.set_xlim(-.2, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("oracle headroom available (dB)")
        ax.set_title(f"{split} · {D.SPLITS[split]['serves']}", loc="left", fontsize=8.6, pad=6)
    axes[0].set_ylabel("realised hard-routing gain over fixed (dB)")
    axes[0].legend(frameon=False, fontsize=7.2, loc="upper left", handletextpad=.3, borderpad=.2)
    fig.suptitle("Routing gain versus available toolbox complementarity — parametric suite v3",
                 x=.008, ha="left", fontsize=9.6)
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(path_stem + ".pdf")
    fig.savefig(path_stem + ".png", dpi=300)
    plt.close(fig)


# ------------------------------------------------------------------ entry point
def main(argv=None):
    ap = argparse.ArgumentParser(description="parametric suite v3: splits, bootstrap, E3")
    ap.add_argument("--out", default="outputs/b2v3")
    ap.add_argument("--n-boot", type=int, default=D.N_BOOT)
    ap.add_argument("--scale", choices=["none", "log"], default="log",
                    help="log(marg_var), asinh(marg_kurt) before standardisation")
    ap.add_argument("--results", default=None,
                    help="where tables/figures go; default --out for --scale none (frozen), "
                         "--out/analysis_log for --scale log. Inputs are always read from --out")
    ap.add_argument("--min-headroom", type=float, default=0.05,
                    help="below this the recovered fraction is undefined, not zero")
    a = ap.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt, pandas as pd
    plt.rcParams.update({"savefig.dpi": 300, "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": INK, "ytick.color": INK,
                         "axes.grid": True, "grid.alpha": .16, "grid.linewidth": .5,
                         "figure.facecolor": "white"})

    rows, P, Z13, meta, union = assemble(a.out, a.scale)
    inp = a.out
    a.out = a.results or (inp if a.scale == "none" else os.path.join(inp, "analysis_log"))
    os.makedirs(a.out, exist_ok=True)
    print(f"scale correction: {a.scale}; results -> {a.out}", flush=True)
    toolbox_idx = D.toolbox_indices()
    for tb, idx in toolbox_idx.items():
        if len(idx) != D.EXPECTED_TOOLBOX_SIZE[tb]:
            raise RuntimeError(f"{tb}: {len(idx)} candidates, expected "
                               f"{D.EXPECTED_TOOLBOX_SIZE[tb]}")
    n_files, n_checked = verify_cells_against_assembly(inp, rows, P, union)
    print(f"assembled {len(rows)} cells x {len(union)} candidates; "
          f"{n_checked} rows in {n_files} cell files re-verified byte-identical", flush=True)

    print("\nfolds")
    records, counts = {}, {}
    for split in D.SPLIT_ORDER:
        per_tb, c = run_split(P, Z13, meta, split, toolbox_idx)
        counts[split] = c
        for tb, per_dom in per_tb.items():
            records[(split, tb)] = per_dom

    problems = integrity(P, records, toolbox_idx, a.min_headroom)
    if problems:
        for p in problems:
            print("  ! " + p)
        raise RuntimeError("integrity gates failed; the run is aborted rather than reported")

    # ---- bootstrap, paired across every arm ------------------------------------------------
    arms = {f"{split}|{tb}": records[(split, tb)] for split in D.SPLIT_ORDER
            for tb in D.TOOLBOX_ORDER}
    draws = bootstrap(arms, n_boot=a.n_boot, seed=D.BOOTSTRAP_SEED)

    summary, main_rows, fam_rows, head_rows = {}, [], [], []
    for tb in D.TOOLBOX_ORDER:
        for split in D.SPLIT_ORDER:
            per_dom = records[(split, tb)]
            A = np.concatenate(per_dom)
            mi, ma = macro_micro(per_dom, col=1)
            _, hm = macro_micro(per_dom, col=2)
            d = draws[f"{split}|{tb}"]
            glo, ghi = ci(d["gain_macro"])
            mlo, mhi = ci(d["gain_micro"])
            hlo, hhi = ci(d["headroom_macro"])
            summary[(split, tb)] = {"gain_macro": ma, "gain_lo": glo, "gain_hi": ghi}
            main_rows.append(dict(
                benchmark="parametric_v3", toolbox=tb, split=split,
                serves=D.SPLITS[split]["serves"],
                calibration_levels=str(D.SPLITS[split]["calibration"]),
                test_levels=str(D.SPLITS[split]["test"]),
                gain_macro_db=ma, gain_macro_lo=glo, gain_macro_hi=ghi,
                gain_micro_db=mi, gain_micro_lo=mlo, gain_micro_hi=mhi,
                macro_minus_micro_db=ma - mi,
                oracle_headroom_macro_db=hm, headroom_lo=hlo, headroom_hi=hhi,
                recovered_fraction=(ma / hm if hm > a.min_headroom else np.nan),
                n_queries=int(len(A)), n_domains=len(per_dom),
                queries_per_fold=int(len(A) / len(per_dom))))
            pf_point = per_family_macro(per_dom, col=1)
            pf_head = per_family_macro(per_dom, col=2)
            pf_boot = d["per_family"]
            for fi, fam in enumerate(D.FAMILY_ORDER):
                m = A[:, 0] == fi
                flo, fhi = ci(pf_boot[:, fi])
                fam_rows.append(dict(benchmark="parametric_v3", toolbox=tb, split=split,
                                     family=fam, gain_db=pf_point[fi], gain_lo=flo, gain_hi=fhi,
                                     oracle_headroom_db=pf_head[fi],
                                     recovered_headroom_fraction=(
                                         pf_point[fi] / pf_head[fi]
                                         if pf_head[fi] > a.min_headroom else np.nan),
                                     n_queries=int(m.sum())))
                head_rows.append(dict(benchmark="parametric_v3", split=split, toolbox=tb,
                                      family=fam, is_primitive=True,
                                      fixed_psnr=float(A[m, 3].mean()),
                                      oracle_psnr=float(A[m, 5].mean()),
                                      hard_psnr=float(A[m, 4].mean()),
                                      oracle_headroom_db=pf_head[fi],
                                      hard_gain_db=pf_point[fi],
                                      recovered_headroom_fraction=(
                                          pf_point[fi] / pf_head[fi]
                                          if pf_head[fi] > a.min_headroom else np.nan),
                                      n_queries=int(m.sum())))

        # ---- E3, the primary endpoint, paired on the same resampled domain lists -----------
        e3_draws = (draws[f"S1|{tb}"]["gain_macro"]
                    - .5 * (draws[f"S2|{tb}"]["gain_macro"] + draws[f"S3|{tb}"]["gain_macro"]))
        e3 = (summary[("S1", tb)]["gain_macro"]
              - .5 * (summary[("S2", tb)]["gain_macro"] + summary[("S3", tb)]["gain_macro"]))
        elo, ehi = ci(e3_draws)
        summary[("E3", tb)] = {"gain_macro": e3, "gain_lo": elo, "gain_hi": ehi}
        asym_draws = draws[f"S2|{tb}"]["gain_macro"] - draws[f"S3|{tb}"]["gain_macro"]
        alo, ahi = ci(asym_draws)
        main_rows.append(dict(
            benchmark="parametric_v3", toolbox=tb, split="E3",
            serves="PRIMARY - the cost of coverage",
            calibration_levels="", test_levels="",
            gain_macro_db=e3, gain_macro_lo=elo, gain_macro_hi=ehi,
            gain_micro_db=np.nan, gain_micro_lo=np.nan, gain_micro_hi=np.nan,
            macro_minus_micro_db=np.nan,
            oracle_headroom_macro_db=np.nan, headroom_lo=np.nan, headroom_hi=np.nan,
            recovered_fraction=np.nan, n_queries=np.nan, n_domains=10, queries_per_fold=np.nan))
        main_rows.append(dict(
            benchmark="parametric_v3", toolbox=tb, split="S2-S3",
            serves="descriptive - asymmetry between the two extrapolation directions",
            calibration_levels="", test_levels="",
            gain_macro_db=(summary[("S2", tb)]["gain_macro"] - summary[("S3", tb)]["gain_macro"]),
            gain_macro_lo=alo, gain_macro_hi=ahi,
            gain_micro_db=np.nan, gain_micro_lo=np.nan, gain_micro_hi=np.nan,
            macro_minus_micro_db=np.nan, oracle_headroom_macro_db=np.nan,
            headroom_lo=np.nan, headroom_hi=np.nan, recovered_fraction=np.nan,
            n_queries=np.nan, n_domains=10, queries_per_fold=np.nan))

    MT = pd.DataFrame(main_rows)
    FT = pd.DataFrame(fam_rows)
    HT = pd.DataFrame(head_rows)
    MT.to_csv(os.path.join(a.out, "main_table.csv"), index=False)
    FT.to_csv(os.path.join(a.out, "per_family.csv"), index=False)
    HT.to_csv(os.path.join(a.out, "headroom_source_data.csv"), index=False)
    fig_splits(summary, os.path.join(a.out, "fig_splits"))
    fig_headroom(HT, os.path.join(a.out, "fig_headroom_b2v3"))

    # ---- textual readout -------------------------------------------------------------------
    L = []
    L.append("Parametric suite v3 - interpolation, extrapolation, and the cost of coverage\n")
    L.append(f"{len(rows)} cells = {len(set(meta['domain_name']))} domains x "
             f"{len(D.FAMILY_ORDER)} families x {D.N_LEVELS} levels x {D.N_PHOTOS} photographs; "
             f"{len(union)} union candidates; policy Z13 hard, one denoising call.\n")
    L.append("Estimation counts")
    for split in D.SPLIT_ORDER:
        c = counts[split]
        L.append(f"   {split}  references/fold {sorted(c['references_per_fold'])}   "
                 f"queries/fold {sorted(c['queries_per_fold'])}   "
                 f"cells behind each calibration-best "
                 f"{sorted(c['calibration_cells_per_condition'])}   "
                 f"query cells per condition per fold "
                 f"{sorted(c['query_cells_per_condition_fold'])}")
    L.append("\nPRIMARY endpoint E3 - dB of gain lost moving from interpolation to extrapolation")
    for tb in D.TOOLBOX_ORDER:
        e = summary[("E3", tb)]
        L.append(f"   {tb:12s} {e['gain_macro']:+6.3f} dB   "
                 f"[{e['gain_lo']:+.3f}, {e['gain_hi']:+.3f}]")
    L.append("\nDescriptive - gain over fixed, family-macro, by split")
    for tb in D.TOOLBOX_ORDER:
        for split in D.SPLIT_ORDER:
            r = MT[(MT.toolbox == tb) & (MT.split == split)].iloc[0]
            L.append(f"   {tb:12s} {split}  {r.gain_macro_db:+6.3f} dB "
                     f"[{r.gain_macro_lo:+.3f}, {r.gain_macro_hi:+.3f}]   "
                     f"headroom {r.oracle_headroom_macro_db:5.2f} dB   "
                     f"recovered {r.recovered_fraction:5.0%}   "
                     f"micro {r.gain_micro_db:+6.3f} (macro - micro "
                     f"{r.macro_minus_micro_db:+.4f})")
    L.append("\nExtrapolation asymmetry (S2 - S3); a non-zero value is itself a finding")
    for tb in D.TOOLBOX_ORDER:
        r = MT[(MT.toolbox == tb) & (MT.split == "S2-S3")].iloc[0]
        L.append(f"   {tb:12s} {r.gain_macro_db:+6.3f} dB "
                 f"[{r.gain_macro_lo:+.3f}, {r.gain_macro_hi:+.3f}]")
    L.append("\nPer family, S1 interpolation")
    for tb in D.TOOLBOX_ORDER:
        s = FT[(FT.toolbox == tb) & (FT.split == "S1")]
        L.append(f"   {tb}")
        for _, r in s.iterrows():
            L.append(f"      {r.family:12s} gain {r.gain_db:+6.3f} "
                     f"[{r.gain_lo:+.3f}, {r.gain_hi:+.3f}]   "
                     f"headroom {r.oracle_headroom_db:5.2f}   "
                     f"recovered {r.recovered_headroom_fraction:5.0%}   n {r.n_queries}")
    L.append("\nIntegrity")
    L.append(f"   policy                     Z13 hard, 13 coordinates, one call")
    L.append(f"   scale correction           {a.scale}")
    L.append(f"   arms excluded              anchored, hybrid, NIQE-selected - none entered")
    L.append(f"   NIQE                       recorded during generation, read by nothing here")
    L.append(f"   joins                      explicit row keys with cardinality assertions")
    L.append(f"   candidate map              by name; S_SwinIR and S_SwinIR_s15 aliased")
    L.append(f"   headroom >= 0              OK")
    L.append(f"   gain <= headroom           OK")
    L.append(f"   PSNR rows re-verified      {n_checked} rows in {n_files} cell files")
    L.append(f"   bootstrap                  {a.n_boot} replicates, unit = content domain, paired")
    L.append("\nLimitations, stated rather than fixed")
    L.append("   Ten content domains is a small resampling unit; every interval rests on ten "
             "points.")
    L.append("   Synthetic noise throughout; neither suite contains real sensor noise.")
    L.append("   One photograph population; agreement with the discrete suite is agreement about "
             "noise design, not content generality.")
    L.append("   Dropping the specialists removes the most favourable setting, which makes this "
             "more conservative rather than weaker.")
    txt = "\n".join(L)
    open(os.path.join(a.out, "summary.txt"), "w").write(txt + "\n")
    print("\n" + txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
