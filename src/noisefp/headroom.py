"""When does blind routing exploit the complementarity a toolbox contains?  (discrete suite, B1)

    python -m noisefp.headroom --out outputs/sec6

One point per toolbox x primitive degradation family.

    x = H_f = PSNR(oracle, f) - PSNR(fixed, f)      the opportunity that exists
    y = G_f = PSNR(hard,   f) - PSNR(fixed, f)      the part Z13 hard routing recovers

Everything is rebuilt from the canonical tensors of the current pipeline. No value is copied from a
previous report and none is hard-coded.

METHOD, fixed by the paper and not negotiable inside this script:
  * the policy is Z13 `hard` and only that - one denoising call, nearest individual calibration
    reference, that reference's calibration-best candidate. No anchored arm, no NIQE, no hybrid.
  * `fixed` is the single candidate with the best mean PSNR over the calibration panel, estimated
    on the TRAINING domains of each fold; `oracle` takes the per-cell maximum over candidates.
  * evaluation is leave-one-content-domain-out over the 26 novel conditions.

AGGREGATION, matching the paper's family-macro convention:
  * a point is the mean over the cells of one primitive family, so a family does not count for more
    merely because it holds more conditions or more queries;
  * `mixture` is NOT a primitive family. It is excluded from the scatter and reported separately in
    the source table, flagged `is_primitive=False`.
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np

BLUE, VERM, GREEN, PURPLE = "#0072B2", "#D55E00", "#009E73", "#CC79A7"
GREY, INK = "#9a9a9a", "#333333"
STYLE = {"Operators": (BLUE, "o"), "Specialists": (VERM, "s"),
         "Hybrid": (GREEN, "^"), "Pretrained": (PURPLE, "D")}
TOL = 1e-9


def per_cell(Z, idx, P, lib, nov, n_img, n_dom):
    """(condition index, PSNR_fixed, PSNR_hard, PSNR_oracle) for every evaluated cell."""
    out = []
    for t in range(n_dom):
        tr = [k for k in range(n_dom) if k != t]
        raw = Z[np.ix_(tr, lib)][..., idx].reshape(-1, len(idx))
        ref_cond = np.tile(np.repeat(lib, n_img), len(tr))
        mu, sd = raw.mean(0), raw.std(0); sd = np.where(sd < 1e-9, 1.0, sd)
        R = (raw - mu) / sd
        Pc = P[np.ix_(tr, lib)]
        best_of = {c: int(Pc[:, j].mean(axis=(0, 1)).argmax()) for j, c in enumerate(lib)}
        fixed = int(Pc.mean(axis=(0, 1, 2)).argmax())
        for ci in nov:
            for ii in range(n_img):
                q = (Z[t, ci, ii][idx] - mu) / sd
                cand = best_of[ref_cond[int(((R - q) ** 2).sum(1).argmin())]]
                out.append((ci, P[t, ci, ii, fixed], P[t, ci, ii, cand], P[t, ci, ii].max()))
    return np.array(out, dtype=float)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/sec6")
    ap.add_argument("--sec3", default="outputs/sec3")
    ap.add_argument("--n-images", type=int, default=30)
    ap.add_argument("--min-headroom", type=float, default=0.05,
                    help="below this the recovered fraction is undefined, not zero")
    a = ap.parse_args(argv)

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt, pandas as pd
    from matplotlib.lines import Line2D
    from noisefp import bench
    from noisefp.z17 import REPRESENTATIONS
    os.makedirs(a.out, exist_ok=True)
    plt.rcParams.update({"savefig.dpi": 300, "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": INK, "ytick.color": INK,
                         "axes.grid": True, "grid.alpha": .16, "grid.linewidth": .5,
                         "figure.facecolor": "white"})

    # ---- keys, checked rather than assumed -------------------------------------------------
    z = np.load(f"{a.sec3}/z17.npz", allow_pickle=True)
    Z = z["Z"][:, :, :a.n_images]; n_img = Z.shape[2]
    doms, conds, lib, nov = bench.axes()
    assert list(z["domains"]) == doms,  "descriptor tensor domain axis does not match the benchmark"
    assert list(z["conds"]) == conds,   "descriptor tensor condition axis does not match"
    idx = REPRESENTATIONS["Z13"]
    assert len(idx) == 13, "the policy under test is Z13"
    fam_of = {i: bench.family(c) for i, c in enumerate(conds)}

    d = bench.frozen(); zn = list(d["zoo_neural"])
    TB = {"Operators":   d["P_classical"][:, :, :n_img],
          "Specialists": d["P_neural"][:, :, :n_img, 0:14],
          "Pretrained":  d["P_neural"][:, :, :n_img, 16:24]}
    mb = bench.mixed_best()                      # its axes are validated against the frozen grid
    if mb is not None:
        TB["Hybrid"] = mb[0][:, :, :n_img]
    TB = {k: TB[k] for k in ["Operators", "Specialists", "Hybrid", "Pretrained"] if k in TB}

    rows, problems = [], []
    for tb, P in TB.items():
        assert P.shape[:3] == (len(doms), len(conds), n_img), f"{tb}: PSNR tensor axes disagree"
        C = per_cell(Z, idx, P, lib, nov, n_img, len(doms))
        fam = np.array([fam_of[int(c)] for c in C[:, 0]])
        for f in sorted(set(fam)):
            m = fam == f
            fx, hd, orc = C[m, 1].mean(), C[m, 2].mean(), C[m, 3].mean()
            H, G = orc - fx, hd - fx
            if H < -TOL: problems.append(f"{tb}/{f}: negative headroom {H:+.6f}")
            if G > H + 1e-6: problems.append(f"{tb}/{f}: gain {G:+.6f} exceeds headroom {H:+.6f}")
            rows.append(dict(benchmark="discrete", toolbox=tb, family=f,
                             is_primitive=(f != "mixture"),
                             fixed_psnr=fx, oracle_psnr=orc, hard_psnr=hd,
                             oracle_headroom_db=H, hard_gain_db=G,
                             recovered_headroom_fraction=(G / H if H > a.min_headroom else np.nan),
                             n_queries=int(m.sum())))
        print(f"  {tb:12s} " + "  ".join(
            f"{f}:{int((fam==f).sum())}" for f in sorted(set(fam))), flush=True)

    T = pd.DataFrame(rows)
    T.to_csv(f"{a.out}/headroom_source_data.csv", index=False)

    print("\nintegrity")
    print(f"  policy                      Z13 hard, {len(idx)} coordinates, one call")
    print(f"  arms excluded               anchored, hybrid, NIQE-selected - none entered")
    print(f"  joins                       tensor axes asserted equal to bench.axes(), not positional")
    print(f"  headroom >= 0               {'OK' if not any('negative headroom' in p for p in problems) else 'FAIL'}")
    print(f"  gain <= headroom            {'OK' if not any('exceeds' in p for p in problems) else 'FAIL'}")
    print(f"  cells per point             {T.n_queries.min()}-{T.n_queries.max()}")
    for p in problems: print("  !", p)

    # ---- figure ---------------------------------------------------------------------------
    S = T[T.is_primitive]
    fig, ax = plt.subplots(figsize=(6.4, 5.3))
    hi = S.oracle_headroom_db.max() * 1.10
    lo = min(-0.4, S.hard_gain_db.min() - .5)
    for frac, lab in ((.25, "25%"), (.5, "50%"), (.75, "75%")):
        ax.plot([0, hi], [0, frac * hi], color=GREY, lw=.7, alpha=.45, zorder=1)
        ax.text(hi * .995, frac * hi * .995, lab, fontsize=6.2, color="#8a8a8a",
                ha="right", va="bottom")
    ax.plot([0, hi], [0, hi], color=GREY, lw=1.1, ls=(0, (4, 3)), zorder=1)
    ax.text(hi * .995, hi * .985, "100% of oracle", fontsize=7, color="#777777",
            ha="right", va="top")
    ax.axhline(0, color=INK, lw=.9, zorder=2)

    for tb in TB:
        col, mk = STYLE[tb]
        s = S[S.toolbox == tb]
        ax.scatter(s.oracle_headroom_db, s.hard_gain_db, s=38, marker=mk, facecolor=col,
                   edgecolor="white", linewidth=.6, zorder=4, label=tb)
        for _, r in s.iterrows():
            missed = r.oracle_headroom_db > 1.5 and (
                r.hard_gain_db <= 0 or r.hard_gain_db < .5 * r.oracle_headroom_db)
            if r.family in ("impulse", "banding") or missed:
                dy = 7 if r.hard_gain_db > .8 * r.oracle_headroom_db else -10
                # labels of the same family from different toolboxes land on top of each other in
                # the upper cluster, so each toolbox writes on its own side
                left = tb in ("Hybrid", "Pretrained")
                ax.annotate(r.family, (r.oracle_headroom_db, r.hard_gain_db),
                            textcoords="offset points", xytext=(-8 if left else 8, dy),
                            ha="right" if left else "left", fontsize=6.6,
                            color="#c0392b" if missed else "#555555",
                            fontweight="bold" if missed else "normal")
    ax.set_xlim(-.2, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("oracle headroom available (dB)")
    ax.set_ylabel("realised hard-routing gain over fixed (dB)")
    ax.set_title("Routing gain versus available toolbox complementarity\n"
                 "discrete suite · primitive families · one point per toolbox × family",
                 loc="left", fontsize=9, pad=9)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", handletextpad=.3, borderpad=.2,
              bbox_to_anchor=(.005, .995))
    fig.tight_layout()
    fig.savefig(f"{a.out}/fig_headroom_b1.pdf")
    fig.savefig(f"{a.out}/fig_headroom_b1.png", dpi=300)
    plt.close(fig)

    # ---- textual summary ------------------------------------------------------------------
    L = []
    L.append("Headroom vs realised routing gain - discrete suite, Z13 hard, primitive families\n")
    L.append(f"{len(S)} points ({S.toolbox.nunique()} toolboxes x "
             f"{S.family.nunique()} primitive families); mixtures excluded from the scatter and "
             f"kept in the source table with is_primitive=False.\n")
    L.append("Largest opportunity (oracle headroom):")
    for _, r in S.nlargest(5, "oracle_headroom_db").iterrows():
        L.append(f"   {r.toolbox:12s} {r.family:12s} H = {r.oracle_headroom_db:6.2f} dB   "
                 f"G = {r.hard_gain_db:+6.2f}   recovered {r.recovered_headroom_fraction:5.0%}")
    L.append("\nBest recovery of the opportunity that was there:")
    for _, r in S.dropna(subset=["recovered_headroom_fraction"]).nlargest(
            5, "recovered_headroom_fraction").iterrows():
        L.append(f"   {r.toolbox:12s} {r.family:12s} recovered {r.recovered_headroom_fraction:5.0%}"
                 f"   (H = {r.oracle_headroom_db:.2f}, G = {r.hard_gain_db:+.2f})")
    miss = S[(S.oracle_headroom_db > 1.0) &
             ((S.hard_gain_db <= 0) | (S.hard_gain_db < .5 * S.oracle_headroom_db))]
    L.append("\nMissed opportunities - the complementarity is present and is not recovered:")
    if len(miss) == 0:
        L.append("   none above the 1 dB headroom threshold")
    for _, r in miss.sort_values("oracle_headroom_db", ascending=False).iterrows():
        L.append(f"   {r.toolbox:12s} {r.family:12s} H = {r.oracle_headroom_db:6.2f} dB   "
                 f"G = {r.hard_gain_db:+6.2f}   recovered {r.recovered_headroom_fraction:5.0%}")
    L.append("\nPer toolbox, over primitive families:")
    for tb in TB:
        s = S[S.toolbox == tb]
        fr = s.dropna(subset=["recovered_headroom_fraction"])
        L.append(f"   {tb:12s} headroom {s.oracle_headroom_db.mean():5.2f} dB   "
                 f"gain {s.hard_gain_db.mean():+5.2f} dB   "
                 f"median recovered {fr.recovered_headroom_fraction.median():5.0%}   "
                 f"families with negative gain {int((s.hard_gain_db < 0).sum())}/{len(s)}")
    txt = "\n".join(L)
    open(f"{a.out}/headroom_summary.txt", "w").write(txt + "\n")
    print("\n" + txt)


if __name__ == "__main__":
    main()
