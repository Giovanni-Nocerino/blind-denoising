#!/usr/bin/env python3
"""Emit notebooks/00b_studies.ipynb."""
import json, os

C = []
def md(s): C.append({"cell_type": "markdown", "metadata": {}, "id": f"m{len(C)}",
                     "source": s.strip("\n").splitlines(True)})
def co(s): C.append({"cell_type": "code", "metadata": {}, "id": f"c{len(C)}",
                     "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)})

md(r"""
# 00b — the four studies beside the discrete suite

Liu's supervised classifier, the reference budget, the parametric suite, and SIDD. Same rule as
`00a`: this notebook computes, the figure notebooks read `csv/`. Same descriptor, same aggregation,
same bootstrap, except where a design makes that impossible — and every such place is named in the
text below rather than left for a reader to discover.

**Three things here are new relative to the frozen tables, all deliberate and all declared.**

1. *Liu* is recomputed with the **v2 specialists**, as everywhere else in the paper. The frozen Liu
   tables were built against v1, so the Specialists column moves and the other three do not. Both
   are written; v2 is primary.
2. *The parametric suite* drops the 15/15 photograph-identity half-split. References already
   exclude the held-out domain, so the half-split protected against nothing and halved the
   references, the queries and the cells behind each calibration estimate. The frozen protocol is
   still computed, as a declared robustness line.
3. *SIDD* is recomputed with the v2 specialists on the validation blocks, SIDD Small included: the
   v2 rescoring landed on 19 Sep, so every covering-the-hole row now carries `status=final` and is
   quotable. The status column and the guard below are kept, not because anything is outstanding,
   but because they are what would catch a future half-rescored table.

The Hybrid reference-free column belongs to `00a`, not here; it has landed and that notebook
reports it.
""")

co(r"""
import os, sys, hashlib, time
import numpy as np, pandas as pd

FINAL = os.path.abspath("..") if os.path.isdir(os.path.join("..", "lib")) else os.getcwd()
os.chdir(FINAL); sys.path.insert(0, os.path.join(FINAL, "lib"))

import loaders as L, stats as S, liu as U, scaling as SC, parametric as PA, sidd as SD

pd.set_option("display.width", 220, "display.max_columns", 60)
FMT = lambda x: f"{x:8.3f}"
D = L.load_discrete(scale="log", specialists="v2")
D1 = L.load_discrete(scale="log", specialists="v1")
print(f"cwd {os.getcwd()}  |  late artifacts landed: {L.landed()}")
""")

md(r"""
## 1. Liu's classifier against a like-for-like type router

Four classes, so the comparator is our descriptor restricted to those four and dispatching the same
way. One denoiser call each. The CNN's probabilities come from the frozen arm files; nothing is
retrained. The baseline for both is the best candidate over the four Liu types, fitted per fold.

The primary subset is the four held-out conditions at unseen levels — four of our twenty-six. The
other subsets are reported because the paper must say plainly how narrow the comparison is.
""")

co(r"""
liu_v2 = U.routing_table(D)
liu_v1 = U.routing_table(D1)
liu_v2["specialists"] = "v2"; liu_v1["specialists"] = "v1"
liu = pd.concat([liu_v2, liu_v1], ignore_index=True)
S.write(liu, "liu_routing")

prim = liu[(liu.subset == "primary (4 unseen levels)") & (liu.specialists == "v2")]
print(prim.pivot_table(index=["arm_label", "seen_type_accuracy"], columns="pool_label",
                       values="cnn_minus_z13").to_string(float_format=FMT))
print("\nCNN minus Z13 type router, dB. Positive means the supervised classifier wins.")
d = (liu_v2[liu_v2.subset == "primary (4 unseen levels)"]
     .set_index(["arm", "pool_label"]).cnn_minus_z13
     - liu_v1[liu_v1.subset == "primary (4 unseen levels)"]
     .set_index(["arm", "pool_label"]).cnn_minus_z13)
print(f"\nspecialists v2 minus v1, same quantity: "
      f"{d.xs('Specialists', level='pool_label').mean():+.3f} dB on average over the arms")
""")

co(r"""
acc = U.type_accuracy(D)
S.write(acc, "liu_type_accuracy")
print(acc[acc.condition == "all four"][["arm_label", "accuracy", "seen_type_accuracy"]]
      .to_string(index=False, float_format=FMT))
print("\nleft: type accuracy one level outside the training set. right: accuracy on the levels seen.")
print("\nby class, resize 1x against 9x (the prediction written before the runs):")
print(acc[acc.arm.isin(["resize_b1", "resize_b9_s7752", "z13_type_router"])]
      .pivot_table(index="condition", columns="arm_label", values="accuracy")
      .to_string(float_format=FMT))
""")

co(r"""
# the other subsets: how much of our suite the comparison can reach at all
print(liu_v2[liu_v2.arm == "crop_b9_s7752"]
      .pivot_table(index=["subset", "n_conditions"], columns="pool_label", values="cnn_minus_z13")
      .to_string(float_format=FMT))
print("\nOutside the four-class taxonomy the CNN cannot name the corruption; the column is still")
print("computed because it must be reported, not because it is a fair comparison.")
""")

md(r"""
## 2. The reference budget

The symmetric answer to "you gave the CNN nine times the images". The router fits nothing, so the
matching resource is references, not compute: the same fourteen calibration conditions on 30, 60,
120 and 270 photographs per training domain, the extra ones from positions 90–329 with noise seeds
disjoint from everything in the frozen suite. Queries, labels and PSNR are untouched, so the arms
are paired cell by cell.

This is also the paper's second-realization evidence: an arm that uses the extra references is a
partial rerun of the calibration side under new noise, and the gain does not move.
""")

co(r"""
scal = SC.table(D)
S.write(scal, "library_scaling")
print(scal.pivot_table(index="pool_label", columns="refs_per_condition", values="gain")
      .to_string(float_format=FMT))
print("\nchange from the frozen n = 30, with the paired interval:")
print(scal[scal.refs_per_condition == 270][["pool_label", "vs_base", "vs_base_lo", "vs_base_hi",
                                            "vs_base_significant"]].to_string(index=False, float_format=FMT))
print(f"\nexact-oracle rate, 30 -> 270: "
      f"{scal[scal.refs_per_condition==30].exact_oracle.mean():.3f} -> "
      f"{scal[scal.refs_per_condition==270].exact_oracle.mean():.3f}")
""")

md(r"""
## 3. The parametric suite

Six severity levels per family, three splits, and E3 = gain(S1) − ½[gain(S2) + gain(S3)] as the
primary endpoint: what coverage of the severity range is worth.

**The protocol change.** The frozen run split the thirty photograph identities into fifteen
references and fifteen queries *on top of* leaving one content domain out. References already
exclude the held-out domain, and photograph 7 of one domain is not photograph 7 of another, so the
half-split excluded nothing the fold had not excluded and halved the references, the queries, and
the cells behind each calibration estimate. Both are computed; the unified one is primary.

**Resampling.** Both studies resample content domains and photograph identities jointly, at 5,000
replicates. The parametric benchmark resampled domains only until 22 Sep 2026; the point estimate
is the same cell mean either way, and the domains-only interval was the NARROWER of the two, so the
joint scheme is the conservative choice as well as the consistent one.
""")

co(r"""
t0 = time.time()
par_u, fam_u = PA.tables(use_halves=False)
par_h, fam_h = PA.tables(use_halves=True)
par = pd.concat([par_u, par_h], ignore_index=True)
S.write(par, "parametric_splits")
S.write(pd.concat([fam_u, fam_h], ignore_index=True), "parametric_per_family")
print(f"both protocols in {time.time()-t0:.0f}s\n")
print(par[par.split.isin(["S1", "S2", "S3"])]
      .pivot_table(index=["toolbox", "split"], columns="protocol", values="gain")
      .to_string(float_format=FMT))
""")

co(r"""
e3 = par[par.split.isin(["E3", "S2-S3"])]
print("E3, the primary endpoint, and the asymmetry of the two extrapolations:\n")
for prot in ("unified", "halves"):
    sub = e3[e3.protocol == prot]
    print(f"  {prot}")
    for _, r in sub.iterrows():
        print(f"    {r.toolbox:11s} {r.split:6s} {r.gain:+7.3f} "
              f"[{r.lo:+7.3f}, {r.hi:+7.3f}]")
print("\nwhat the unified protocol buys, per fold:")
print(par_u[par_u.split == "S1"][["toolbox", "references_per_fold", "queries_per_fold",
                                  "cells_per_calibration_condition"]].to_string(index=False))
print(par_h[par_h.split == "S1"][["toolbox", "references_per_fold", "queries_per_fold",
                                  "cells_per_calibration_condition"]].to_string(index=False))
""")

md(r"""
## 4. SIDD

Real sensor noise, and the only place in the paper where the router is used outside the envelope it
was calibrated on. The section exists to state the size and the direction of the failure, not to
claim a result: on SIDD the router loses to the fixed choice a deployment would have made, and
loses several times less than the level-only heuristic a practitioner would otherwise use.

Blocks of one photograph are not independent, so the bootstrap resamples SIDD **images**.
""")

co(r"""
V = SD.load_validation(D, specialists="v2")
cost, landing = SD.cost(D, V)
S.write(cost, "sidd_cost"); S.write(landing, "sidd_landing")
print(f"{len(V['ids'])} validation blocks from {len(set(V['images']))} images, "
      f"noisy PSNR median {np.median(V['noisy_psnr']):.2f} dB\n")
print(cost.pivot_table(index=["arm", "metric"], columns="pool_label", values="value")
      .to_string(float_format=FMT))
print("\nwhere the Z13 arm lands in the synthetic library:")
print(landing.head(8).to_string(index=False))
""")

co(r"""
env = SD.envelope(D, V)
S.write(env, "sidd_envelope")
print("coordinates of a SIDD block against the library's own 1-99% range:\n")
print(env.sort_values("share_outside", ascending=False)
      .head(8)[["coordinate", "library_p1", "library_p99", "sidd_median", "share_outside"]]
      .to_string(index=False, float_format=FMT))
""")

co(r"""
Sm = SD.load_small(D, specialists="v2")
cov = SD.covering(D, V, Sm)
if cov is not None:
    S.write(cov, "sidd_covering")
    print(f"SIDD Small metrics in use for the specialists: {Sm['specialists_metrics']}\n")
    print(cov[cov.arm == "Z13"][["pool_label", "library", "gain", "regret", "status"]]
          .to_string(index=False, float_format=FMT))
    bad = cov[cov.status != "final"]
    if len(bad):
        print(f"\n{len(bad)} rows are NOT for quotation: they combine a v1 SIDD Small selection "
              "with v2 scoring. See raw/pending/sidd_small_v2/README.md.")

    # The paper table. This subsection asks one question - does a handful of real references
    # repair the routing once the query leaves the calibrated envelope - and that question is
    # about Z13. The level-only arm belongs to the validation contrast above, where it stands for
    # the heuristic a practitioner would deploy against the SAME synthetic calibration we have;
    # putting it back here would answer a different question (which descriptor is better on a
    # real-noise library) that this subsection does not ask. Every arm stays in the CSV.
    paper = cov[cov.arm == "Z13"][["pool_label", "library", "gain", "gain_lo", "gain_hi",
                                   "regret", "regret_lo", "regret_hi"]]
    S.write(paper, "sidd_covering_paper",
            caption="Routing on SIDD validation blocks as real references enter the library.",
            label="tab:sidd_covering")
    print("\nthe table for the paper (Z13, the arm this subsection is about):\n")
    print(paper.to_string(index=False, float_format=FMT))
""")

md(r"""
## 5. Gate

Frozen values, asserted. The parametric and Liu checks are run against the *frozen* protocol
(halves, v1 specialists), because that is what the frozen numbers were computed under; the primary
tables above are the new ones and are deliberately different.
""")

co(r"""
def close(a, b, tol, what):
    if abs(a - b) > tol:
        raise AssertionError(f"{what}: {a:+.4f}, frozen {b:+.4f}")
    print(f"[ok] {what:56s} {a:+.3f}")

# Liu, frozen protocol: v1 specialists
p1 = liu_v1[liu_v1.subset == "primary (4 unseen levels)"].set_index(["arm", "pool_label"])
for (arm, pool), want in [(("resize_b1", "Classical"), -0.051), (("resize_b1", "Specialists"), 0.026),
                          (("resize_b1", "General-purpose"), -0.059), (("resize_b1", "Hybrid"), -0.031),
                          (("crop_b9_s7752", "Specialists"), 0.341),
                          (("crop_b9_s7752", "Classical"), 0.160),
                          (("resize_bicubic_b1", "Hybrid"), -0.355)]:
    close(float(p1.loc[(arm, pool), "cnn_minus_z13"]), want, 3e-3, f"Liu v1 {arm} / {pool}")
close(float(U.load_arm("resize_b1")["seen_accuracy"]), 0.8108, 1e-3, "Liu seen-type, resize 1x")
close(float(U.load_arm("resize_b9_s2508")["seen_accuracy"]), 0.9069, 1e-3,
      "Liu seen-type, resize 9x matched steps")

# reference budget
sc = scal.set_index(["pool_label", "refs_per_condition"])
for pool, want in [("Classical", -0.042), ("Specialists", -0.093), ("General-purpose", 0.008),
                   ("Hybrid", 0.028)]:
    close(float(sc.loc[(pool, 270), "vs_base"]), want, 3e-3, f"library 270 - 30, {pool}")

# parametric
# Operators was 0.477 until 22 Sep 2026, when the `wavelet` candidate was excluded from every pool
# (see loaders.EXCLUDED_CANDIDATES). It was the identity, and it was the best candidate for banding
# at the three strongest levels, so the S3 dispatch table used to prescribe no processing. The
# other two pools are unchanged: Pretrained never carried the slot and Hybrid never dispatched it.
# On 22 Sep 2026 the level index was reordered by SEVERITY (parametric.SEVERITY_ORDER): `poisson`
# and `annular` had their level index running against severity, so S1/S2/S3 were calibrated on the
# wrong end for those two families. Every parametric value moved. The parameter-ordering values,
# for the record: unified 0.337 / 0.233 / 0.656, halves 0.393 / 0.286 / 0.717.
#
# The HALVES protocol is no longer gated. It is still computed above and still written to
# csv/parametric_splits.csv under protocol="halves", but the paper reports the unified protocol and
# nothing downstream reads the halves rows. To gate it again, assert against these severity-ordered
# values: Operators 0.073 [-0.226, 0.369], Pretrained 0.146, Hybrid 0.555 - and note that the
# Operators interval crosses zero, which is why it is not a claim the paper makes.
#
# The protocol the paper reports. This was unguarded until 22 Sep 2026, when the only parametric
# gate was the halves line; these are the values a reader can check against the text.
pu = par_u.set_index(["toolbox", "split"])
for tb, want in [("Operators", 0.295), ("Pretrained", 0.190), ("Hybrid", 0.608)]:
    close(float(pu.loc[(tb, "E3"), "gain"]), want, 2e-3, f"parametric E3 unified, {tb}")
for (tb, sp), want in [(("Operators", "S1"), 1.679), (("Operators", "S2"), 2.031),
                       (("Operators", "S3"), 0.737), (("Pretrained", "S1"), 0.518),
                       (("Pretrained", "S3"), 0.345), (("Hybrid", "S1"), 1.747),
                       (("Hybrid", "S2"), 1.342), (("Hybrid", "S3"), 0.937)]:
    close(float(pu.loc[(tb, sp), "gain"]), want, 2e-3, f"parametric unified {sp}, {tb}")

# SIDD validation with v2
cv = cost.set_index(["arm", "pool_label", "metric"])
close(float(cv.loc[("Z13", "Specialists", "gain vs synthetic fixed"), "value"]), -1.014, 3e-3,
      "SIDD validation, Z13, specialists v2")
close(float(cv.loc[("level-only", "Specialists", "gain vs synthetic fixed"), "value"]), -5.391, 3e-3,
      "SIDD validation, level-only, specialists v2")
close(float(cv.loc[("Z13", "Specialists", "headroom"), "value"]), 2.520, 3e-3,
      "SIDD validation headroom, specialists v2")
close(float(cv.loc[("Z13", "Classical", "gain vs synthetic fixed"), "value"]), -3.293, 3e-3,
      "SIDD validation, Z13, classical")

print("\nwritten:", ", ".join(sorted(f for f in os.listdir("csv") if f.endswith(".csv"))))
print("late artifacts:", {k: ("landed" if v else "NOT YET") for k, v in L.landed().items()})
""")

nb = {"cells": C, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
      "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "notebooks", "00b_studies.ipynb")
json.dump(nb, open(out, "w"), indent=1)
print(f"{len(C)} cells -> {out}")
