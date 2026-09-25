"""Parametric suite v3 - the two-call anchored arm, as a SECONDARY, clearly labelled analysis.

    python -m noisefp.b2v3_anchored --out outputs/b2v3

CPU, seconds, no denoiser. Everything it needs is already in `cells/` - both PSNR and NIQE were
recorded for all 23 candidates on all 18,000 cells - so this adds no compute at all.

WHAT THIS IS, AND WHAT IT IS NOT.
  `hard`          one denoising call: the candidate of the nearest calibration reference.
  `anchored`      at most two calls: run hard and fixed, keep the one with LOWER NIQE. When hard
                  and fixed coincide it is one call. Ties within 1e-12 choose fixed. This is the
                  only deployable arm here - NIQE is no-reference.
  `pair_oracle`   max PSNR of those same two outputs. NOT A METHOD: it needs the clean image. It is
                  the ceiling of any two-call arbiter whatsoever, and exists so that the anchored
                  gain can be read as a fraction of what was available rather than as a bare dB.
  `global_oracle` per-cell max over all candidates of the toolbox - the B=K ceiling.

The point of the decomposition is to separate two questions the single `hard` number confuses:
is there anything to win by arbitrating between hard and fixed, and how much of it does NIQE
actually win. `pair_oracle` answers the first, `anchored / pair_oracle` the second.

THE FREEZE IS NOT TOUCHED. E3 on Z13 `hard` remains the primary endpoint and is computed by
`b2v3_analysis`, which this module does not modify and whose outputs it does not overwrite.
Everything here is secondary and is written under its own `anchored_*` filenames. NIQE was recorded
during generation precisely so that this could be done afterwards without re-running anything.
"""
from __future__ import annotations
import argparse, os, pickle

import numpy as np

from noisefp import b2v3_design as D
from noisefp import b2v3_analysis as A

#: Frozen from the v2 protocol: ties in the arbitration metric choose the fixed anchor.
NIQE_TIE_TOL = 1e-12

#: Record layout of one query row.
COLS = ["family", "gain_hard", "gain_anchored", "gain_pair_oracle", "gain_global_oracle",
        "switched", "harmful", "arbiter_correct", "n_calls", "fixed_psnr"]
CI = {c: i for i, c in enumerate(COLS)}
GAIN_COLS = ["gain_hard", "gain_anchored", "gain_pair_oracle", "gain_global_oracle"]


def load_niqe(out_dir, rows, union):
    """The NIQE tensor, joined on explicit row keys with a cardinality assertion."""
    key_of = {D.row_key(r): i for i, r in enumerate(rows)}
    S = np.full((len(rows), len(union)), np.nan)
    seen = np.zeros(len(rows), dtype=bool)
    groups = {}
    for r in rows:
        groups.setdefault((int(r["level"]), r["family"], r["domain_name"]), None)
    for (level, family, domain) in groups:
        path = os.path.join(out_dir, "cells", f"L{level}_{family}_{domain}.pkl")
        with open(path, "rb") as fh:
            z = pickle.load(fh)
        if list(z["candidate_ids"]) != list(union):
            raise RuntimeError(f"{path}: candidate order differs from the union")
        if z.get("nr_metric") != "niqe":
            raise RuntimeError(f"{path}: arbitration metric is {z.get('nr_metric')}, expected niqe")
        block = np.asarray(z["niqe"], dtype=float)
        for k, srow in zip(z["row_keys"], block):
            i = key_of[k]
            if seen[i]:
                raise RuntimeError(f"row key {k} appears in more than one cell file")
            S[i] = srow
            seen[i] = True
    if not seen.all():
        raise RuntimeError(f"{int((~seen).sum())} manifest rows have no NIQE")
    if not np.isfinite(S).all():
        raise RuntimeError("the assembled NIQE tensor contains non-finite values")
    return S


def run_split(P, S, Z13, meta, split, toolbox_idx):
    """Per-domain query records for one split and every toolbox."""
    role = meta["split"][split]
    fam_index = {f: i for i, f in enumerate(D.FAMILY_ORDER)}
    domains = sorted(set(meta["domain"].tolist()))
    is_ref = (role == "calibration") & (meta["half"] == "calibration")
    is_qry = (role == "test") & (meta["half"] == "test")

    out = {tb: [] for tb in toolbox_idx}
    for t in domains:
        ref_i = np.flatnonzero(is_ref & (meta["domain"] != t))
        qry_i = np.flatnonzero(is_qry & (meta["domain"] == t))
        ref_cond = meta["condition"][ref_i]
        retrieved = ref_cond[A.nearest_reference(Z13, ref_i, qry_i)]

        for tb, idx in toolbox_idx.items():
            Pc, Sc = P[:, idx], S[:, idx]
            best_of = {c: int(Pc[ref_i[ref_cond == c]].mean(0).argmax())
                       for c in sorted(set(ref_cond.tolist()))}
            fixed = int(Pc[ref_i].mean(0).argmax())
            routed = np.array([best_of[c] for c in retrieved])
            n = len(qry_i)
            ar = np.arange(n)

            p_hard = Pc[qry_i, routed]
            p_fixed = Pc[qry_i, fixed]
            s_hard = Sc[qry_i, routed]
            s_fixed = Sc[qry_i, fixed]
            switched = routed != fixed

            # The arbiter: lower NIQE wins; a tie inside the frozen tolerance chooses fixed.
            take_hard = switched & ((s_fixed - s_hard) > NIQE_TIE_TOL)
            p_anchored = np.where(take_hard, p_hard, p_fixed)
            p_pair = np.maximum(p_hard, p_fixed)
            p_global = Pc[qry_i].max(1)
            n_calls = np.where(switched, 2.0, 1.0)

            # Did the arbiter pick the better of the two? Only defined where it had a choice.
            arbiter_correct = np.where(switched,
                                       (np.abs(p_anchored - p_pair) <= 1e-12).astype(float), 0.0)
            harmful = (switched & (p_hard < p_fixed)).astype(float)

            if not np.all(np.isclose(p_anchored, p_hard) | np.isclose(p_anchored, p_fixed)):
                raise RuntimeError(f"{split}/{tb}: an anchored PSNR is neither hard nor fixed")
            if np.any(p_global + 1e-9 < p_pair):
                raise RuntimeError(f"{split}/{tb}: pair oracle exceeds the global oracle")

            fam = np.array([fam_index[f] for f in meta["family"][qry_i]])
            out[tb].append(np.stack([fam, p_hard - p_fixed, p_anchored - p_fixed,
                                     p_pair - p_fixed, p_global - p_fixed,
                                     switched.astype(float), harmful, arbiter_correct,
                                     n_calls, p_fixed], axis=1))
    return out


def _suff(per_dom, n_fam=10):
    """(sums, counts) per domain x family x column - the bootstrap never re-touches the rows."""
    n_dom, n_col = len(per_dom), len(COLS)
    sums = np.zeros((n_dom, n_fam, n_col))
    cnt = np.zeros((n_dom, n_fam))
    for d, Ablk in enumerate(per_dom):
        fam = Ablk[:, 0].astype(int)
        for c in range(1, n_col):
            np.add.at(sums[d, :, c], fam, Ablk[:, c])
        np.add.at(cnt[d], fam, 1.0)
    return sums, cnt


def macro(sums, cnt, col, picks=None):
    """Family-macro of one column over a (possibly resampled) domain list."""
    if picks is None:
        s, c = sums.sum(0), cnt.sum(0)
        return float((s[:, CI[col]] / c).mean())
    S_, C_ = sums[picks].sum(1), cnt[picks].sum(1)
    return (S_[:, :, CI[col]] / C_).mean(1)


def main(argv=None):
    ap = argparse.ArgumentParser(description="secondary: the two-call anchored arm and its ceiling")
    ap.add_argument("--out", default="outputs/b2v3")
    ap.add_argument("--n-boot", type=int, default=D.N_BOOT)
    ap.add_argument("--min-headroom", type=float, default=0.05)
    a = ap.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt, pandas as pd
    plt.rcParams.update({"savefig.dpi": 300, "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#bbbbbb", "axes.labelcolor": A.INK,
                         "text.color": A.INK, "xtick.color": A.INK, "ytick.color": A.INK,
                         "axes.grid": True, "grid.alpha": .16, "grid.linewidth": .5,
                         "figure.facecolor": "white"})

    rows, P, Z13, meta, union = A.assemble(a.out)
    S = load_niqe(a.out, rows, union)
    toolbox_idx = D.toolbox_indices()
    print(f"assembled {len(rows)} cells x {len(union)} candidates, PSNR and NIQE", flush=True)

    records = {}
    for split in D.SPLIT_ORDER:
        for tb, per_dom in run_split(P, S, Z13, meta, split, toolbox_idx).items():
            records[(split, tb)] = per_dom

    rng = np.random.default_rng(D.BOOTSTRAP_SEED)
    n_dom = 10
    picks = rng.integers(0, n_dom, size=(a.n_boot, n_dom))

    main_rows, fam_rows = [], []
    point, draws = {}, {}
    for tb in D.TOOLBOX_ORDER:
        for split in D.SPLIT_ORDER:
            per_dom = records[(split, tb)]
            sums, cnt = _suff(per_dom)
            blk = np.concatenate(per_dom)
            p = {c: macro(sums, cnt, c) for c in COLS[1:]}
            b = {c: macro(sums, cnt, c, picks) for c in GAIN_COLS}
            point[(split, tb)] = p
            draws[(split, tb)] = b
            sw = blk[:, CI["switched"]].sum()
            # The honest denominator is what ARBITRATION had to win, not the gain over fixed:
            # hard and anchored share the whole routing component, and dividing by the total
            # would flatter any arbiter.
            head = p["gain_pair_oracle"] - p["gain_hard"]
            real = p["gain_anchored"] - p["gain_hard"]
            rec = (real / head if head > a.min_headroom else np.nan)
            row = dict(benchmark="parametric_v3", arm="secondary_anchored", toolbox=tb, split=split,
                       gain_hard_db=p["gain_hard"], gain_anchored_db=p["gain_anchored"],
                       gain_pair_oracle_db=p["gain_pair_oracle"],
                       gain_global_oracle_db=p["gain_global_oracle"],
                       anchored_minus_hard_db=real,
                       arbitration_headroom_db=head,
                       arbiter_efficiency=rec,
                       switch_rate=p["switched"], harmful_switch_rate=p["harmful"],
                       harmful_given_switch=(blk[:, CI["harmful"]].sum() / sw if sw else np.nan),
                       arbiter_accuracy_given_switch=(blk[:, CI["arbiter_correct"]].sum() / sw
                                                      if sw else np.nan),
                       mean_denoiser_calls=p["n_calls"], n_queries=len(blk))
            for c in GAIN_COLS:
                lo, hi = A.ci(b[c])
                row[c + "_lo"], row[c + "_hi"] = lo, hi
            d_anch = b["gain_anchored"] - b["gain_hard"]
            row["anchored_minus_hard_lo"], row["anchored_minus_hard_hi"] = A.ci(d_anch)
            main_rows.append(row)

            for fi, fam in enumerate(D.FAMILY_ORDER):
                m = blk[:, 0] == fi
                sw_f = blk[m, CI["switched"]].sum()
                fam_rows.append(dict(
                    benchmark="parametric_v3", toolbox=tb, split=split, family=fam,
                    gain_hard_db=float(blk[m, CI["gain_hard"]].mean()),
                    gain_anchored_db=float(blk[m, CI["gain_anchored"]].mean()),
                    gain_pair_oracle_db=float(blk[m, CI["gain_pair_oracle"]].mean()),
                    oracle_headroom_db=float(blk[m, CI["gain_global_oracle"]].mean()),
                    switch_rate=float(blk[m, CI["switched"]].mean()),
                    harmful_given_switch=(float(blk[m, CI["harmful"]].sum() / sw_f)
                                          if sw_f else np.nan),
                    arbiter_accuracy_given_switch=(float(blk[m, CI["arbiter_correct"]].sum() / sw_f)
                                                   if sw_f else np.nan),
                    mean_denoiser_calls=float(blk[m, CI["n_calls"]].mean()),
                    n_queries=int(m.sum())))

    MT = pd.DataFrame(main_rows)
    FT = pd.DataFrame(fam_rows)
    MT.to_csv(os.path.join(a.out, "anchored_main_table.csv"), index=False)
    FT.to_csv(os.path.join(a.out, "anchored_per_family.csv"), index=False)

    # ---- the inference-budget curve ------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.0), sharey=True)
    for ax, split in zip(axes, D.SPLIT_ORDER):
        for tb in D.TOOLBOX_ORDER:
            col, mk = A.STYLE[tb]
            p = point[(split, tb)]
            x = [1.0, p["n_calls"], float(len(toolbox_idx[tb]))]
            y = [p["gain_hard"], p["gain_anchored"], p["gain_global_oracle"]]
            ax.plot(x, y, "-", color=col, lw=1.2, zorder=3)
            ax.scatter(x, y, s=34, marker=mk, facecolor=col, edgecolor="white", linewidth=.6,
                       zorder=4, label=tb if split == D.SPLIT_ORDER[0] else None)
            ax.scatter([2.0], [p["gain_pair_oracle"]], s=42, marker=mk, facecolor="none",
                       edgecolor=col, linewidth=1.1, zorder=4)
        ax.axhline(0, color=A.INK, lw=.9)
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 11, 23])
        ax.set_xticklabels(["1", "2", "5", "11", "23"])
        ax.set_xlabel("denoiser calls per query")
        ax.set_title(f"{split} · {D.SPLITS[split]['serves']}", loc="left", fontsize=8.6, pad=6)
    axes[0].set_ylabel("family-macro gain over fixed (dB)")
    axes[0].legend(frameon=False, fontsize=7.2, loc="upper left", handletextpad=.3, borderpad=.2)
    fig.suptitle("What the second denoiser call buys — filled: realised · hollow at 2: "
                 "pair-oracle ceiling · right end: B=K oracle",
                 x=.008, ha="left", fontsize=9.4)
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(os.path.join(a.out, "fig_anchored_budget.pdf"))
    fig.savefig(os.path.join(a.out, "fig_anchored_budget.png"), dpi=300)
    plt.close(fig)

    # ---- readout ---------------------------------------------------------------------------
    L = []
    L.append("Parametric suite v3 - SECONDARY: the two-call anchored arm and its ceiling\n")
    L.append("hard = 1 call. anchored = at most 2, arbitrated by NIQE (lower wins, ties -> fixed).")
    L.append("'available' = pair_oracle - hard, the dB that ARBITRATION could win; 'realised' =")
    L.append("anchored - hard, what NIQE actually wins; 'eff' is their ratio.")
    L.append("pair_oracle = max PSNR of those same two outputs: NOT a method, it needs the clean")
    L.append("image. It is the ceiling of any two-call arbiter. global_oracle is the B=K ceiling.")
    L.append("E3 on Z13 hard remains the primary endpoint and is untouched by this file.\n")
    for tb in D.TOOLBOX_ORDER:
        L.append(f"{tb}")
        L.append(f"   {'split':5s} {'hard':>8s} {'anchored':>9s} {'realised':>20s} "
                 f"{'available':>9s} {'eff':>5s} {'B=K':>7s} {'calls':>6s} {'switch':>7s} "
                 f"{'harm|sw':>8s} {'arb acc':>8s}")
        for split in D.SPLIT_ORDER:
            r = MT[(MT.toolbox == tb) & (MT.split == split)].iloc[0]
            L.append(f"   {split:5s} {r.gain_hard_db:+8.3f} {r.gain_anchored_db:+9.3f} "
                     f"{r.anchored_minus_hard_db:+8.3f} "
                     f"[{r.anchored_minus_hard_lo:+.3f},{r.anchored_minus_hard_hi:+.3f}] "
                     f"{r.arbitration_headroom_db:+9.3f} {r.arbiter_efficiency:5.0%} "
                     f"{r.gain_global_oracle_db:+7.3f} {r.mean_denoiser_calls:6.2f} "
                     f"{r.switch_rate:7.1%} {r.harmful_given_switch:8.1%} "
                     f"{r.arbiter_accuracy_given_switch:8.1%}")
        L.append("")
    L.append("Non-impulse family-macro (the same numbers with impulse dropped)")
    for tb in D.TOOLBOX_ORDER:
        for split in D.SPLIT_ORDER:
            s = FT[(FT.toolbox == tb) & (FT.split == split) & (FT.family != "impulse")]
            L.append(f"   {tb:11s} {split}  hard {s.gain_hard_db.mean():+6.3f}   "
                     f"anchored {s.gain_anchored_db.mean():+6.3f}   "
                     f"pair oracle {s.gain_pair_oracle_db.mean():+6.3f}")
    L.append("\nThe flat-headroom question: does the router switch where there is nothing to win?")
    L.append("   families ordered by available headroom, S1 interpolation\n")
    for tb in D.TOOLBOX_ORDER:
        L.append(f"   {tb}")
        s = FT[(FT.toolbox == tb) & (FT.split == "S1")].sort_values("oracle_headroom_db")
        L.append(f"      {'family':12s} {'headroom':>9s} {'switch':>7s} {'harm|sw':>8s} "
                 f"{'hard':>8s} {'anchored':>9s} {'rescued':>8s}")
        for _, r in s.iterrows():
            L.append(f"      {r.family:12s} {r.oracle_headroom_db:9.2f} {r.switch_rate:7.1%} "
                     f"{r.harmful_given_switch:8.1%} {r.gain_hard_db:+8.3f} "
                     f"{r.gain_anchored_db:+9.3f} "
                     f"{r.gain_anchored_db - r.gain_hard_db:+8.3f}")
        L.append("")
    txt = "\n".join(L)
    open(os.path.join(a.out, "anchored_summary.txt"), "w").write(txt + "\n")
    print("\n" + txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
