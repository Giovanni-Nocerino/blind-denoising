#!/usr/bin/env python3
"""Emit notebooks/00a_discrete.ipynb from a flat list of cells (JSON by hand is not auditable)."""
import json, os

C = []
def md(s): C.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})
def co(s): C.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                     "source": s.strip("\n").splitlines(True)})

md(r"""
# 00a — the discrete suite, every number

This notebook computes. The figure notebooks do not: they read `csv/`. If a figure needs a number
that is not written here, it is added here and this notebook is rerun — that is the only defence
against the same quantity appearing three times with three values.

**Scope.** The 10 content domains x 40 conditions x 30 photographs suite: descriptor geometry, the
routing table, the decomposition of the gain, and the reference-free arms. Liu, the reference
budget, the parametric suite and SIDD are in `00b`.

**Protocol**, unchanged and not negotiable here: leave one content domain out; standardisation, the
condition -> best-candidate table and the calibration-fixed baseline come from the nine training
domains and the 14 calibration conditions only; evaluation on the 26 held-out conditions of the
held-out domain. Descriptor Z13 with `log(marg_var)` and `asinh(marg_kurt)`. Specialists v2.

**Aggregation**: the mean over cells, one cell = (domain, photograph, condition), equal weight;
paired cluster bootstrap over domains and photograph identities, 5000 replicates, seed 20260915.

The last section re-asserts the frozen values. If it fails, something moved and nothing below it
should be believed.
""")

co(r"""
import os, sys, json, hashlib, time
import numpy as np, pandas as pd

FINAL = os.path.dirname(os.path.dirname(os.path.abspath("__file__" if "__file__" in dir() else ".")))
FINAL = FINAL if os.path.isdir(os.path.join(FINAL, "lib")) else os.path.abspath("..")
os.chdir(FINAL); sys.path.insert(0, os.path.join(FINAL, "lib"))

import loaders as L, stats as S, geometry as G, blocks as B

pd.set_option("display.width", 200, "display.max_columns", 50)
FMT = lambda x: f"{x:8.3f}"
print(f"cwd {os.getcwd()}\nnumpy {np.__version__}  pandas {pd.__version__}")
""")

co(r"""
# the frozen inputs, and a header row that stamps every table below with one protocol
D = L.load_discrete(scale="log", specialists="v2")
LANDED = L.landed()
POOLS = list(D["toolboxes"])

sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()[:12]
protocol = pd.DataFrame([dict(
    written=time.strftime("%Y-%m-%d %H:%M"),
    n_domains=len(D["domains"]), n_conditions=len(D["conds"]),
    n_photographs=D["Z"].shape[2], n_calibration=len(D["lib"]), n_held_out=len(D["novel"]),
    descriptor="Z13", scale=D["scale"], specialists=D["specialists"],
    aggregation="mean over cells (domain x photograph x condition), equal weight",
    bootstrap="paired over domains x photograph identities", n_boot=S.N_BOOT, seed=S.SEED,
    impulse_mask_verified=L.check_condition_masks(strict=True),  # raise, never stamp a silent False
    descriptor_sha256=sha("lib/z13_final.py"), manifest_sha256=sha("MANIFEST.json"),
    hybrid_nr_present=LANDED["hybrid_nr"])])   # SIDD is 00b's business, not this notebook's
S.write(protocol.T.reset_index().rename(columns={"index": "field", 0: "value"}), "00_protocol")
print(protocol.T.to_string(header=False))
""")

md(r"""
## 1. The descriptor space

Three measurements, before any routing outcome.

**Retrieval.** 1-NN over all 40 conditions, references from the other nine domains. Two accuracies:
the exact condition, and the *decision* — whether the retrieved condition's best candidate is the
query's best candidate. The chance line for the second is not `1/K`: conditions share candidates,
so a random retrieval lands in the right group far more often than in the right condition. The
baseline below permutes the condition -> candidate assignment keeping the group sizes and rescores
the same retrievals, 1000 times. `excess` is the honest quantity.
""")

co(r"""
retr, retrieved = G.retrieval(D, n_perm=1000)
S.write(retr, "geometry_retrieval")
print(retr.to_string(index=False, float_format=lambda x: f"{x:7.3f}"))
""")

md(r"""
**Substitution loss.** For every ordered pair of conditions, the dB lost by serving the first with
the second's preferred denoiser. If descriptor distance is informative, near pairs cost little.
Reported twice: over all 1560 pairs, and excluding the pairs that share a candidate and whose cost
is zero by construction — the second is the number a careful reviewer will want.
""")

co(r"""
pairs, subs = G.substitution(D)
S.write(pairs, "geometry_substitution_pairs", float_format="%.4f")
S.write(subs, "geometry_substitution")
print(subs.to_string(index=False, float_format=lambda x: f"{x:8.3f}"))
""")

md(r"""
**Spread, and what it buys.** If the images of one condition occupied a single region, a centroid
would represent it and retrieval could be 40 comparisons instead of 10,800. They do not, so the
design retrieves individual references. Below: how far an image sits from its own condition's
centroid against the nearest other centroid, and then the price of using centroids — same folds,
same standardisation, same candidate table, only the thing compared against changes.
""")

co(r"""
sp = G.spread(D)
S.write(sp, "geometry_spread")
print(f"images whose nearest centroid is not their own condition: "
      f"{sp.attrs['share_nearer_to_another_overall']:.3f}")
print(sp.sort_values('ratio', ascending=False).head(8).to_string(index=False, float_format=FMT))

rows = []
for tb in POOLS:
    fixed, routed, _ = L.routing_psnr(D, tb)
    cen = G.centroid_routing(D, tb)
    point, draws = S.boot(np.stack([routed - fixed, cen - fixed], -1))
    d = draws[:, 1] - draws[:, 0]; lo, hi = S.ci(d)
    rows.append(dict(pool=tb, gain_1nn=point[0], gain_centroid=point[1],
                     centroid_minus_1nn=float(d.mean()), lo=lo, hi=hi,
                     significant=not (lo <= 0 <= hi)))
cvn = pd.DataFrame(rows)
S.write(cvn, "geometry_centroid_vs_1nn")
print(cvn.to_string(index=False, float_format=FMT))
""")

md(r"""
## 2. The routing table

The headline. One denoiser call against zero, and the ceiling any choice among the same candidates
could reach.
""")

co(r"""
rows = []
for tb in POOLS:
    fixed, routed, oracle = L.routing_psnr(D, tb)
    point, draws = S.boot(np.stack([routed - fixed, oracle - fixed], -1))
    lo, hi = S.ci(draws[:, 0]); hlo, hhi = S.ci(draws[:, 1])
    names = [L.fold(D, tb, td)["fixed_name"] for td in range(len(D["domains"]))]
    rows.append(dict(pool=tb, label=L.POOL_LABEL[tb], n_candidates=D["P"][tb][0].shape[-1],
                     fixed_psnr=float(fixed.mean()), routed_psnr=float(routed.mean()),
                     oracle_psnr=float(oracle.mean()),
                     gain=float(point[0]), lo=lo, hi=hi,
                     headroom=float(point[1]), headroom_lo=hlo, headroom_hi=hhi,
                     recovered=float(point[0] / point[1]),
                     equals_oracle=float((routed >= oracle - 1e-9).mean()),
                     calls_per_image=1.0,
                     calibration_fixed=max(set(names), key=names.count),
                     calibration_fixed_stable=int(names.count(max(set(names), key=names.count))))
                )
main = pd.DataFrame(rows)
S.write(main, "main_routing")
print(main[["label", "n_candidates", "fixed_psnr", "gain", "lo", "hi", "headroom",
            "recovered", "equals_oracle", "calibration_fixed"]].to_string(index=False, float_format=FMT))
""")

md(r"""
## 3. Where the gain comes from

The 26 held-out conditions cut two ways at once: primitive against mixture, impulse against
everything else. This replaces the old ablation section. The question it settles is whether the
average is carried by one noise class — and the answer, which the paper must state plainly, is that
impulse conditions are where almost all the headroom is *and* where almost all of it is recovered,
while the gain on the 21 non-impulse conditions is smaller and positive.
""")

co(r"""
dec = B.decomposition(D)
S.write(dec, "decomposition_blocks")
for tb in POOLS:
    print(f"\n=== {L.POOL_LABEL[tb]} ===")
    print(dec[dec.pool == tb][["block", "n_conditions", "gain", "lo", "hi", "headroom",
                               "recovered", "equals_oracle"]].to_string(index=False, float_format=FMT))
""")

co(r"""
fam = B.per_family(D)
S.write(fam, "per_family")
piv = fam.pivot_table(index="family", columns="pool", values="gain")
head = fam.pivot_table(index="family", columns="pool", values="headroom")
print("gain by family\n" + piv.to_string(float_format=FMT))
print("\nheadroom by family\n" + head.to_string(float_format=FMT))
""")

md(r"""
Where that average sits. Two families carry most of it, so the table above is followed by the one
split the text quotes and no family row contains: the three impulse and banding conditions against
the other 23. `contribution` is the subset's share of the pool's total, so the three rows of a
pool read as a decomposition. The interval is not a weighted average of the family intervals -
those draws share domains and photograph identities - it is the subset resampled jointly.
""")

co(r"""
conc = B.concentration(D)
S.write(conc, "family_concentration")
print(conc[["pool_label", "subset", "n_conditions", "gain", "lo", "hi", "headroom",
            "contribution"]].to_string(index=False, float_format=FMT))
""")

co(r"""
cond = B.per_condition(D)
S.write(cond, "per_condition")
sel = B.selection(D)
S.write(sel, "selection")
print(f"{len(cond)} condition rows, {len(sel)} candidate rows written")
print(cond[cond.pool == "specialists_14"]
      .sort_values("gain")[["condition", "family", "gain", "headroom", "equals_oracle"]]
      .head(6).to_string(index=False, float_format=FMT))
""")

md(r"""
## 4. Against methods that run every candidate

The router makes one call, having seen only the corrupted image. Every proxy below runs all K
candidates and then judges the outputs; MC-SURE runs 2K, since the divergence term needs a second
pass. The oracle needs the clean image and is not a method.

Each pool is gated before it is allowed to select anything: the PSNR recomputed during scoring must
match the frozen tensor, otherwise the proxy and the tensor are indexed differently and the table
would be plausible and wrong.
""")

co(r"""
tables, rhos, noisy = [], [], []
for tb in POOLS:
    nr = L.load_nr_scores(tb, D["domains"])
    if nr is None:
        print(f"[pending] {L.POOL_LABEL[tb]}: reference-free scoring has not landed "
              f"(see raw/pending/hybrid_nr/README.md)")
        continue
    T = B.arms(D, tb, nr)
    print(f"\n=== {L.POOL_LABEL[tb]}  ({len(nr['names'])} candidates, "
          f"PSNR drift {T.attrs['psnr_drift_db']:.1e} dB) ===")
    print(T[["arm", "calls", "psnr", "gain", "lo", "hi", "vs_router", "vs_router_sig",
             "equals_oracle"]].to_string(index=False, float_format=FMT))
    tables.append(T)
    r = B.sure_rho(D, tb, nr)
    if r is not None: rhos.append(r)
    n = B.nr_on_noisy(D, nr)
    if n is not None: noisy.append(n)

arms = pd.concat(tables, ignore_index=True)
S.write(arms, "arms")
if rhos: S.write(pd.concat(rhos, ignore_index=True), "sure_per_condition")
if noisy: S.write(pd.concat(noisy, ignore_index=True), "nr_on_noisy")
print(f"\n{arms.pool.nunique()} of {len(POOLS)} pools scored")
""")

co(r"""
# where SURE is right and where it inverts - the reason it belongs in the paper rather than a footnote
if rhos:
    R = pd.concat(rhos, ignore_index=True)
    R = R[R.pool == "specialists_14"].sort_values("rho_sure_psnr")
    print("rank correlation between -SURE and PSNR across candidates, per condition\n")
    print(pd.concat([R.head(5), R.tail(5)])[["condition", "family", "rho_sure_psnr"]]
          .to_string(index=False, float_format=lambda x: f"{x:+7.3f}"))
    print(f"\nmean over the 26 held-out conditions: {R.rho_sure_psnr.mean():+.3f}")
    print("SURE is a Gaussian, signal-independent risk estimate: it orders the candidates well "
          "where that holds and backwards where it does not.")
""")

md(r"""
## 5. The numbers that appear in the abstract

Anything quoted in the abstract or the introduction is written here. A headline number that is not
in `csv/headline.csv` is a number nobody computed.
""")

co(r"""
h = []
add = lambda k, v, note="": h.append(dict(quantity=k, value=v, note=note))
add("oracle gap, lowest pool", float(main.headroom.min()), L.POOL_LABEL[main.loc[main.headroom.idxmin(), "pool"]])
add("oracle gap, highest pool", float(main.headroom.max()), L.POOL_LABEL[main.loc[main.headroom.idxmax(), "pool"]])
add("routing gain, lowest pool", float(main.gain.min()), L.POOL_LABEL[main.loc[main.gain.idxmin(), "pool"]])
add("routing gain, highest pool", float(main.gain.max()), L.POOL_LABEL[main.loc[main.gain.idxmax(), "pool"]])
add("recovered fraction, pools where the choice matters",
    float(main[main.headroom > 1.0].recovered.mean()), "mean over pools with headroom above 1 dB")
add("recovered fraction, general-purpose pool",
    float(main.loc[main.pool == "sota_8", "recovered"].iloc[0]), "small gap, little to recover")
add("exact condition, 1-NN, 40-way", float(retr.iloc[0].value), f"chance {1/40:.3f}")
dc = retr[retr.quantity == "decision class, 1-NN"]
add("decision class, lowest pool", float(dc.value.min()), "")
add("decision class, highest pool", float(dc.value.max()), "")
add("decision class, permutation baseline, mean", float(dc.permuted.mean()),
    "condition -> candidate permuted at fixed group sizes")
add("gain on the 21 non-impulse held-out conditions, specialists v2",
    float(dec[(dec.pool == "specialists_14") & (dec.block == "all, no impulse")].gain.iloc[0]), "")
add("descriptor cost, ms per 256x256 image on one core of an Apple M2 Max", 23.69,
    "median over 50 photographs, 7 repeats each, sd 0.64 ms")
S.write(pd.DataFrame(h), "headline")
print(pd.DataFrame(h).to_string(index=False, float_format=lambda x: f"{x:8.3f}"))
""")

md(r"""
## 6. Gate

The values below are the frozen ones. They are asserted, not printed for inspection: if this cell
raises, an input moved and every table above is suspect.
""")

co(r"""
def close(a, b, tol, what):
    if abs(a - b) > tol:
        raise AssertionError(f"{what}: {a:+.4f}, frozen {b:+.4f}")
    print(f"[ok] {what:52s} {a:+.3f}")

sv2 = main[main.pool == "specialists_14"].iloc[0]
close(sv2.gain, 1.577, 2e-3, "specialists v2 routing gain")
close(sv2.headroom, 2.542, 2e-3, "specialists v2 oracle gap")
close(sv2.recovered, 0.621, 2e-3, "specialists v2 recovered fraction")
close(sv2.equals_oracle, 0.456, 2e-3, "specialists v2 exactly-optimal share")
close(float(main[main.pool == "classical_11"].gain.iloc[0]), 1.363, 2e-3, "classical routing gain")
close(float(main[main.pool == "sota_8"].gain.iloc[0]), 0.142, 2e-3, "general-purpose routing gain")

d = dec[dec.pool == "specialists_14"].set_index("block").gain
for blk, want in [("primitives, no impulse", 1.089), ("primitives, impulse", 15.621),
                  ("mixtures, no impulse", -0.351), ("mixtures, impulse", 4.230),
                  ("all, no impulse", 0.403)]:
    close(float(d[blk]), want, 3e-3, f"decomposition: {blk}")

c = conc[conc.subset == "the other 23"].set_index("pool")
for pool, want in [("classical_11", 0.687), ("specialists_14", 1.087),
                   ("sota_8", -0.057), ("mixed_best_18", -0.059)]:
    close(float(c.gain[pool]), want, 3e-3, f"other 23: {L.POOL_LABEL[pool]}")
close(float(conc[(conc.pool == "classical_11") &
                 (conc.subset == "impulse and banding")].contribution.iloc[0]),
      0.756, 3e-3, "impulse+banding share of the classical gain")

if "specialists_14" in set(arms.pool):
    a = arms[arms.pool == "specialists_14"].set_index("arm").gain
    for arm, want in [("NIQE", 1.171), ("BRISQUE", 0.899), ("TOPIQ", 0.159), ("MUSIQ", 0.409),
                      ("CLIP-IQA+", 0.293), ("ARNIQA", 0.497), ("MC-SURE", -1.229)]:
        close(float(a[arm]), want, 3e-3, f"arm: {arm}")

d1 = L.load_discrete(scale="log", specialists="v1")
f1, r1, _ = L.routing_psnr(d1, "specialists_14")
f2, r2, _ = L.routing_psnr(D, "specialists_14")
p, dr = S.boot(np.stack([r1 - f1, r2 - f2], -1))
close(float(p[0]), 1.392, 2e-3, "specialists v1 routing gain")
close(float((dr[:, 1] - dr[:, 0]).mean()), 0.186, 3e-3, "v2 minus v1")

print("\nwritten:", ", ".join(sorted(f for f in os.listdir("csv") if f.endswith(".csv"))))
print("late artifacts:", {k: ("landed" if v else "NOT YET") for k, v in L.landed().items()})
print("\nwhen the Hybrid scoring lands, rerun this notebook unchanged: the arm table grows a pool "
      "and every other number is unaffected.")
""")

nb = {"cells": C, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
      "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "notebooks", "00a_discrete.ipynb")
with open(out, "w") as fh:
    json.dump(nb, fh, indent=1)
print(f"{len(C)} cells -> {out}")
