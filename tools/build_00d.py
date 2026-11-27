#!/usr/bin/env python3
"""Emit notebooks/00d_decision.ipynb."""
import json, os
C = []
def md(s): C.append({"cell_type": "markdown", "metadata": {}, "id": f"m{len(C)}",
                     "source": s.strip("\n").splitlines(True)})
def co(s): C.append({"cell_type": "code", "metadata": {}, "id": f"c{len(C)}",
                     "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)})

md(r"""
# 00d — the decision-class number, taken apart

The paper's most quotable sentence is that the descriptor identifies the exact corruption in six
images out of ten and the preferred denoiser in more than eight. It is also the sentence a reviewer
will press hardest, so this notebook does not compute one number: it computes four nested ones and
prints them together, because only the first two are what the sentence says.

    A  exact condition        the retrieved reference carries the query's own condition
    B  decision class         the retrieved condition's best candidate IS the query condition's
                              best candidate                                <- the quotable number
    D  routing decision       inside the routing protocol (14 calibration references, 26 held-out
                              queries), the routed candidate is the best candidate of the query's
                              own condition
    E  per-image optimum      the routed candidate is the best candidate for THIS photograph

B says the space is organised by treatment: corruptions that call for the same denoiser sit
together. E says something much stronger and much rarer, because a condition's best candidate is
not every photograph's best candidate. **Quoting B and letting a reader hear E is the one
dishonesty available here**, and the defence is to print them side by side, with the ceiling that
separates them.

Three baselines, since an accuracy without one means nothing:

* **chance = 1/K**, the line the old draft drew. It is wrong and it flatters us: conditions share
  candidates, so a random retrieval is right far more often than 1/K.
* **permuted**: permute the condition → candidate assignment keeping the group sizes and rescore
  the same retrievals. Computed in closed form here and cross-checked against a thousand draws.
* **majority**: always answer with the most common best candidate. This is not a strawman — it is
  what the calibration-fixed baseline does, so it is a real method's accuracy.
""")

co(r"""
import os, sys
import numpy as np, pandas as pd

FINAL = os.path.abspath("..") if os.path.isdir(os.path.join("..", "lib")) else os.getcwd()
os.chdir(FINAL); sys.path.insert(0, os.path.join(FINAL, "lib"))
import loaders as L, stats as S, decision as X, geometry as G

pd.set_option("display.width", 220, "display.max_columns", 40)
FMT = lambda x: f"{x:7.3f}"
D = L.load_discrete(scale="log", specialists="v2")
print(f"{len(D['domains'])} domains x {len(D['conds'])} conditions x {D['Z'].shape[2]} photographs")
""")

md(r"""
## 1. The geometry setting

References from all 40 conditions of the other nine content domains; every image is a query. This
is a measurement of the descriptor space, not of the routing protocol — that comes in section 3.
""")

co(r"""
geo, retrieved, pref, exact = X.geometry_table(D)
S.write(geo, "decision_geometry")
print(geo.pivot_table(index="quantity", columns="pool_label", values="value", sort=False)
      .reindex(["A exact condition", "B decision class", "permuted baseline", "majority baseline",
                "B - permuted", "B - majority", "B - A"])
      .to_string(float_format=FMT))
print("\nwith intervals, and whether a difference excludes zero:\n")
for _, r in geo[geo.quantity.str.startswith("B -")].iterrows():
    print(f"  {r.pool_label:16s} {r.quantity:14s} {r.value:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]"
          f"  {'excludes zero' if r.significant else 'CROSSES ZERO'}")
""")

co(r"""
# the closed-form permutation baseline against a thousand draws - they must agree
mc, _ = G.retrieval(D, n_perm=1000)
mc = mc[mc.quantity == "decision class, 1-NN"].set_index("pool")
chk = []
for tb in D["toolboxes"]:
    closed = float(geo[(geo.pool == tb) & (geo.quantity == "permuted baseline")].value.iloc[0])
    chk.append(dict(pool_label=L.POOL_LABEL[tb], closed_form=closed,
                    monte_carlo=float(mc.loc[tb, "permuted"]),
                    mc_lo=float(mc.loc[tb, "permuted_lo"]), mc_hi=float(mc.loc[tb, "permuted_hi"]),
                    inside=bool(mc.loc[tb, "permuted_lo"] <= closed <= mc.loc[tb, "permuted_hi"])))
chk = pd.DataFrame(chk)
S.write(chk, "decision_permutation_check")
print(chk.to_string(index=False, float_format=FMT))
assert chk.inside.all(), "the closed form falls outside the Monte-Carlo interval"
print("\n[ok] the closed form is inside the Monte-Carlo interval for every pool")
""")

md(r"""
## 2. The mechanism

The sentence the paper wants is not "the accuracy is high", it is **"the errors fall between
corruptions that share a treatment"**. That is a conditional probability, not a marginal one: when
the retrieval brings back the wrong condition, how often is the decision still right?
""")

co(r"""
cond = X.conditional_table(D, retrieved, pref, exact)
S.write(cond, "decision_conditional")
print(cond.pivot_table(index="given", columns="pool_label", values="decision_correct", sort=False)
      .to_string(float_format=FMT))
print(f"\nshare of images whose condition is retrieved correctly: "
      f"{cond.share_of_images.iloc[0]:.3f}")
print("\nThe second row is the finding. A wrong retrieval is not a wrong decision: it lands on a")
print("condition that calls for the same denoiser most of the time.")
""")

co(r"""
bc = X.by_condition(D, retrieved, pref, exact)
S.write(bc, "decision_by_condition")
print("decision class by family (is one class carrying it?):\n")
print(bc.pivot_table(index="family", columns="pool_label", values="decision_class")
      .to_string(float_format=FMT))
print("\nthe ten conditions where the decision is hardest, specialists pool:\n")
print(bc[bc.pool == "specialists_14"].nsmallest(10, "decision_class")
      [["condition", "family", "held_out", "exact_condition", "decision_class"]]
      .to_string(index=False, float_format=FMT))
""")

co(r"""
# is the number inflated by scoring the calibration conditions as queries too?
split = bc.pivot_table(index="held_out", columns="pool_label",
                       values=["decision_class", "exact_condition"])
S.write(split.stack(future_stack=True).reset_index() if hasattr(pd.DataFrame, "stack") else
        split.reset_index(), "decision_calibration_vs_heldout")
print("decision class, calibration conditions against held-out ones:\n")
print(split.round(3).to_string())
print("\nThey agree, and on the specialists the held-out conditions score HIGHER. So the")
print("quotable number is not an artefact of letting the calibration conditions be queries.")
""")

md(r"""
## 3. The routing setting — where the number stops flattering us

The same descriptor, now inside the protocol that actually picks a denoiser: fourteen calibration
references, twenty-six held-out queries. **D** is the condition-level decision, the same notion as
B. **E** is the per-photograph optimum. **G** is the ceiling: how often the best candidate of the
query's own condition is the best candidate for that photograph — the most any condition-level rule
could score on E, ours included, and a number that has nothing to do with our descriptor.
""")

co(r"""
rt = X.routing_table(D)
S.write(rt, "decision_routing")
acc = rt[rt.quantity.str.match("^[DEFG] ")]
print(acc.pivot_table(index="quantity", columns="pool_label", values="value", sort=False)
      .to_string(float_format=FMT))
print("\nthe dB behind it:\n")
print(rt[rt.quantity.str.contains("dB|share of cells")]
      .pivot_table(index="quantity", columns="pool_label", values="value", sort=False)
      .to_string(float_format=FMT))
""")

co(r"""
# E against its ceiling: how much of what a condition-level rule COULD do, do we do?
piv = rt.pivot_table(index="pool_label", columns="quantity", values="value")
e = piv.filter(like="E routed").iloc[:, 0]; g = piv.filter(like="G best-of-own").iloc[:, 0]
d = piv.filter(like="D routed").iloc[:, 0]; f = piv.filter(like="F calibration-fixed").iloc[:, 0]
out = pd.DataFrame({"D condition-level decision": d, "E per-image optimum": e,
                    "G ceiling of any condition-level rule": g,
                    "E / G": e / g, "F calibration-fixed": f, "E - F": e - f})
S.write(out.reset_index(), "decision_routing_summary")
print(out.to_string(float_format=FMT))
""")

md(r"""
## 4. What may be written

Read the numbers above, then the sentences below, which are the ones the tables support.
""")

co(r"""
g = geo.set_index(["pool", "quantity"]).value
lo = geo.set_index(["pool", "quantity"]).lo; hi = geo.set_index(["pool", "quantity"]).hi
A = float(g.xs("A exact condition", level=1).iloc[0])
B = g.xs("B decision class", level=1)
P = g.xs("permuted baseline", level=1)
M = g.xs("majority baseline", level=1)
c2 = X.conditional_table(D, retrieved, pref, exact)
say = [
 f"the exact condition is retrieved in {A:.3f} of images, against 1/40 = 0.025 by chance",
 f"the decision class is retrieved in {B.min():.3f} to {B.max():.3f}, depending on the pool",
 f"a permutation of the condition -> candidate map at fixed group sizes scores "
 f"{P.min():.3f} to {P.max():.3f}, so the excess is {(B-P).min():+.3f} to {(B-P).max():+.3f}",
 f"always answering with the most common candidate scores {M.min():.3f} to {M.max():.3f}",
 f"when the retrieval brings back the WRONG condition the decision is still right "
 f"{c2[c2.given.str.contains('wrongly')].decision_correct.min():.3f} to "
 f"{c2[c2.given.str.contains('wrongly')].decision_correct.max():.3f} of the time",
 f"inside the routing protocol the routed candidate is the best candidate for that photograph "
 f"{e.min():.3f} to {e.max():.3f} of the time, against a ceiling of {g.xs('G best-of-own condition = best for this photograph (the ceiling of any condition-level rule)', level=1).min() if False else float(out['G ceiling of any condition-level rule'].min()):.3f}"
 f" to {float(out['G ceiling of any condition-level rule'].max()):.3f} for ANY condition-level rule",
]
S.write(pd.DataFrame({"statement": say}), "decision_statements")
for s in say:
    print(" * " + s)
""")

md(r"""
## 5. Gate
""")

co(r"""
def close(a, b, tol, what):
    if abs(a - b) > tol:
        raise AssertionError(f"{what}: {a:+.4f}, expected {b:+.4f}")
    print(f"[ok] {what:52s} {a:+.3f}")

close(A, 0.600, 2e-3, "exact condition, 40-way")
for tb, want in [("classical_11", 0.890), ("specialists_14", 0.829),
                 ("sota_8", 0.860), ("mixed_best_18", 0.826)]:
    close(float(B.loc[tb]), want, 2e-3, f"decision class, {L.POOL_LABEL[tb]}")
assert (B > P).all() and (B > M).all(), "a pool does not beat its own baselines"
print("\n[ok] every pool beats both its permutation and its majority baseline")
print("written:", ", ".join(sorted(f for f in os.listdir("csv") if f.startswith("decision"))))
""")

nb = {"cells": C, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
      "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "notebooks", "00d_decision.ipynb")
json.dump(nb, open(out, "w"), indent=1)
print(f"{len(C)} cells -> {out}")
