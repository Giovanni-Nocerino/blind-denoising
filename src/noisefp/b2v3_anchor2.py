"""Router-internal anchoring - protocol v2. Declares the protocol and holds the shared machinery.

WHY A SECOND PROTOCOL. v1 anchored `hard` against `fixed`, a NON-ROUTED global prior, and arbitrated
with NIQE, an EXTERNAL no-reference model. Both are outside the contribution, so a positive v1 result
would have said that the router needs a crutch. v2 anchors `hard` against the router's own second
retrieval and arbitrates with the router's own descriptor: every component is the fingerprint.

WHAT IS PRE-DECLARED HERE, BEFORE ANY ARBITRATED RESULT IS SEEN. The oracle ceilings of the three
anchors WERE seen first (they are free - the PSNR of every candidate is already in the main run's
matrix) and are what motivated this protocol; that is recorded in the protocol itself. No arbitrated
number was seen. All three anchors, the adaptive scheme and the three-call arm are frozen together
so the winner cannot be picked afterwards.

THE ANCHORS.
  fixed        v1's anchor, carried forward so v2 can replicate the frozen v1 number exactly
  hard2_cond   the denoiser of the second DISTINCT retrieved condition. It often coincides with
               `hard` (47-74%), and that coincidence is a consensus signal, not a failure - see
               the adaptive arm
  hard2_den    walk down the retrieval ranking until the DENOISER changes. Dominates the `fixed`
               anchor in oracle ceiling on all nine split x toolbox cells, at the cost of a worse
               candidate to switch to. When the WHOLE ranking maps to one denoiser - which happens,
               a toolbox can have a single candidate that is best for every calibration condition -
               there is no second option and no second call: the arm keeps `hard`. That is a
               property of the router, not a failure, and it is counted in the arm's mean call
               count rather than patched over with an arbitrary substitute.

THE DEFAULT. v1 defaulted to `fixed` and switched to `hard` only on strict evidence, because `fixed`
was the safe candidate. v2 defaults to `hard` - the router's proposal is the incumbent and the
arbiter may only override it on strict evidence - which is also the convention the reported quantity
(gain over `hard`) is written in. `anchor_fixed_residual_v1rule` keeps v1's convention and exists
purely as a replication check on the new pipeline.

K GRID. v1's selection hit the bottom edge in 19 of 30 folds, so the grid is extended downward to 3.
The upper values are kept: the curve's collapse past 200 is part of the reported robustness
statement.
"""
from __future__ import annotations
import hashlib, json

import numpy as np

from noisefp import b2v3_design as D
from noisefp import b2v3_arbiter as ARB

PROTOCOL_NAME = "b2v3_router_anchors"
PROTOCOL_VERSION = 2

K_GRID = (3, 5, 10, 20, 40, 80, 135, 200, 400)
W_GRID = (0.0, 0.5, 1.0, 2.0)
POOLING = ("cells", "mix")
RANK_DEPTH = 0                   # 0 = the whole ranking; hard2_den never truncates

TIE_TOL = 0.0                    # ties keep the default candidate
ANCHORS = ("fixed", "hard2_cond", "hard2_den")

ARMS_DEPLOYABLE = ("hard",
                   "anchor_fixed_residual",
                   "anchor_hard2cond_residual",
                   "anchor_hard2den_residual",
                   "adaptive_hard2cond",
                   "three_call_residual")
ARMS_REFERENCE = ("anchor_fixed_niqe", "anchor_hard2den_niqe", "anchor_fixed_residual_v1rule")
ARMS_DIAGNOSTIC = ("oracle_fixed", "oracle_hard2cond", "oracle_hard2den",
                   "oracle_triple", "global_oracle")

CALLS = {"hard": 1.0, "anchor_fixed_residual": 2.0, "anchor_hard2cond_residual": 2.0,
         "anchor_hard2den_residual": 2.0, "three_call_residual": 3.0,
         "anchor_fixed_niqe": 2.0, "anchor_hard2den_niqe": 2.0,
         "anchor_fixed_residual_v1rule": 2.0}          # adaptive_hard2cond is measured, not fixed

N_BOOT = D.N_BOOT
BOOTSTRAP_SEED = D.BOOTSTRAP_SEED


def protocol(manifest_hash: str) -> dict:
    p = {
        "protocol_name": PROTOCOL_NAME, "protocol_version": PROTOCOL_VERSION,
        "benchmark_manifest_hash": manifest_hash,
        "supersedes": "b2v3_residual_arbiter v1 (frozen, reported separately)",
        "question": ("does the router's own second retrieval, arbitrated by the router's own "
                     "descriptor, improve the router - with no non-routed candidate and no "
                     "external quality model anywhere in the arm"),
        "anchors": {
            "fixed": "the calibration-panel best; v1's anchor, carried for replication",
            "hard2_cond": "denoiser of the second distinct retrieved condition; may equal hard",
            "hard2_den": "first candidate down the retrieval ranking whose denoiser differs"},
        "default_candidate": ("hard - the arbiter overrides the router's proposal only on strict "
                             "evidence; v1's fixed-default convention is kept only in "
                             "anchor_fixed_residual_v1rule, as a replication check"),
        "adaptive_scheme": ("if the top two retrieved conditions map to the same denoiser, keep "
                            "hard and make ONE call; otherwise make two and arbitrate. The mean "
                            "number of calls is measured, not assumed"),
        "criterion": ("standardized Euclidean distance of the residual's Z13 to a pooled profile of "
                      "true noise fields, plus a leakage term"),
        "k_grid": list(K_GRID), "w_grid": list(W_GRID), "pooling": list(POOLING),
        "rank_depth": "full ranking",
        "no_alternative_rule": ("when no reference cell in the ranking maps to a different denoiser, hard2_den keeps hard and makes one call; the frequency is reported"),
        "selection": ("nested and PER ANCHOR: inside each outer leave-one-domain-out fold an inner "
                      "leave-one-domain-out over the nine training domains picks (K, w, pooling) by "
                      "mean inner gain over hard; the held-out domain played no part in it"),
        "tie_rule": "ties keep the default candidate", "tie_tol": TIE_TOL,
        "arms_deployable": list(ARMS_DEPLOYABLE), "arms_reference": list(ARMS_REFERENCE),
        "arms_diagnostic": list(ARMS_DIAGNOSTIC),
        "calls_per_arm": dict(CALLS),
        "aggregation": "family-macro over the ten primitive families",
        "reported_quantity": "gain over hard, family-macro, paired over content domains",
        "resampling": {"unit": "content domain", "n_boot": N_BOOT, "seed": BOOTSTRAP_SEED,
                       "paired": True},
        "seen_before_freezing": ("the oracle ceiling and the upside/downside ratio of each anchor, "
                                 "which are functions of the main run's PSNR matrix alone and "
                                 "motivated this protocol. No arbitrated result was seen."),
        "prohibited_after_freeze": [
            "choosing the anchor, K, w or the pooling rule on the outer folds",
            "reporting a diagnostic arm as deployable, or an arm without its call count",
            "changing the tie rule, the default candidate or the no-alternative rule",
            "changing the candidate set or the benchmark manifest"],
    }
    p["protocol_hash"] = hashlib.sha256(
        json.dumps(p, sort_keys=True, default=str).encode()).hexdigest()
    return p


# ------------------------------------------------------------------ anchors
def anchor_tables(P, Z13, meta, split, train_domains, query_domain, toolbox_idx,
                  depth=RANK_DEPTH):
    """`hard`, `fixed` and the two `hard2` variants for one (calibration set, query domain).

    Built on v1's `fold_tables`, so `hard` and `fixed` are bit-identical to the frozen study. Both
    `hard2` variants are defined against the ROUTER'S OWN retrieval rather than against the first
    position of the ranking: the two agree except on exact distance ties, where `argmin` and
    `argsort` may pick different cells, and the router's choice is the one that produced `hard`.
    """
    ft = ARB.fold_tables(P, Z13, meta, split, train_domains, query_domain, toolbox_idx)
    if ft is None:
        return None
    ref_i, qry_i, retrieved = ft["ref_i"], ft["qry_i"], ft["retrieved"]
    ref_cond = meta["condition"][ref_i]
    order = ARB.neighbour_order(Z13, ref_i, qry_i)
    if depth:
        order = order[:, :depth]

    conds = np.array(sorted(set(ref_cond.tolist())))
    cond_code = np.searchsorted(conds, ref_cond)          # per reference cell, once
    code = cond_code[order]                               # integers only: no large string gather
    retr_code = np.searchsorted(conds, retrieved)
    ar = np.arange(len(qry_i))

    diff_c = code != retr_code[:, None]
    jc = np.argmax(diff_c, axis=1)
    has_c = diff_c[ar, jc]
    if not has_c.all():
        raise RuntimeError("a query sees only one distinct condition in the whole ranking")
    second_cond_code = code[ar, jc]

    out = {"ref_i": ref_i, "qry_i": qry_i, "retrieved": retrieved, "tables": {}}
    for tb, idx in toolbox_idx.items():
        idx = np.asarray(idx)
        Pc = P[:, idx]
        lut = np.array([idx[int(Pc[ref_i[ref_cond == c]].mean(0).argmax())] for c in conds])
        hard, fixed = ft["tables"][tb]
        h2c = lut[second_cond_code]
        cand = lut[code]
        diff_d = cand != hard[:, None]
        jd = np.argmax(diff_d, axis=1)
        has_d = diff_d[ar, jd]
        h2d = np.where(has_d, cand[ar, jd], hard)         # no alternative -> no second call
        out["tables"][tb] = {"hard": hard, "fixed": np.full(len(qry_i), int(fixed)),
                             "hard2_cond": h2c, "hard2_den": h2d,
                             "consensus": h2c == hard, "has_alternative": has_d,
                             "rank_depth_den": np.where(has_d, jd, -1)}
    return out


def required_pairs(P, Z13, meta, toolbox_idx, domains, nested=True, progress=None):
    """{(row, candidate)} protocol v2 needs, over the same nested configuration set as v1."""
    need = set()
    cfgs = ARB.enumerate_configurations(P, Z13, meta, toolbox_idx, domains, nested)
    for k, c in enumerate(cfgs):
        at = anchor_tables(P, Z13, meta, c["split"], c["train"], c["query"], toolbox_idx)
        if at is None:
            continue
        for tb, T in at["tables"].items():
            for name in ("hard", "fixed", "hard2_cond", "hard2_den"):
                for q, j in zip(at["qry_i"], T[name]):
                    need.add((int(q), int(j)))
        if progress is not None and (k + 1) % 50 == 0:
            progress(k + 1, len(cfgs), len(need))
    return need
