"""Residual-consistency arbitration for the parametric suite v3 - protocol and shared machinery.

This module is the single source of truth for the arbiter study, exactly as `b2v3_design` is for the
benchmark. It declares the protocol, computes its hash, and holds every function the three stages
share. It executes nothing.

WHAT THE STUDY ANSWERS. The anchored arm runs two denoisers - `hard`, proposed by the router, and
`fixed`, the calibration-panel best - and keeps one. Until now that choice was made by NIQE, a
no-reference quality score, which realises only 5-47% of the dB available to arbitration. The
residual-consistency criterion asks a different question: does what a candidate REMOVED look like
the noise the router identified? The study measures whether it arbitrates better, on the binary
decision, over ten content domains, with paired intervals.

WHY THIS RUN NEVER HAS TO BE REPEATED. The expensive quantities are cached per CELL, never
aggregated:

    reference_descriptors.npz   the Z13 descriptor and leakage of the TRUE noise field of every
                                calibration-half reference cell - 60 conditions x 10 domains x 15
                                photographs = 9,000 rows
    query_descriptors.npz       the same two quantities for the residual of every (query cell,
                                candidate) pair the design can ever need, plus its PSNR and NIQE

Every downstream question is then arithmetic on 13-vectors: any neighbourhood size, any pooling
rule, any weight, a full Mahalanobis metric, an abstention rule, a different tie tolerance. None of
them require a denoiser, an image, or a GPU ever again. The only thing that would force a re-run is
changing the candidate set or the benchmark itself.

HOW K IS CHOSEN, AND WHY IT IS NOT CHOSEN ON THE RESULT. The pilot showed the performance curve in K
is flat between 20 and 200 and collapses past 500, with fold-to-fold wiggles larger than the
differences inside the plateau. Reading a maximum off that curve on the evaluation data would be
fitting noise. So K and the leakage weight are selected by a NESTED loop: inside each outer
leave-one-content-domain-out fold, an inner leave-one-domain-out over the nine training domains
picks the pair that maximises the mean inner gain, and the held-out domain is then scored with that
pair, having played no part in choosing it. The selected values are recorded per fold. A fixed
K = 135 - the number of reference cells one calibration condition contributes - is carried alongside
as an a-priori variant, and the whole K curve is reported on the outer folds as a robustness
statement, never as a selection.

ARMS. Deployable: `fixed`, `hard`, `anchored_niqe`, `anchored_residual_nested`,
`anchored_residual_k135`. Diagnostic, and labelled as such wherever they appear because they need
the clean image or the true condition: `anchored_residual_oracle_profile` (the ceiling of the
criterion when the router is right), `pair_oracle` (the ceiling of any two-call arbiter),
`global_oracle` (B=K).
"""
from __future__ import annotations
import hashlib, json

import numpy as np

from noisefp import b2v3_design as D

PROTOCOL_NAME = "b2v3_residual_arbiter"
PROTOCOL_VERSION = 1

#: Neighbourhood sizes. Spans the pilot's plateau and both collapses, so the reported curve shows
#: the method's stability rather than a tuned point.
K_GRID = (10, 20, 40, 80, 135, 200, 400, 800)

#: Leakage weights. 0 isolates mechanism consistency; the pilot used 1.
W_GRID = (0.0, 0.5, 1.0, 2.0)

#: The a-priori neighbourhood: one calibration condition's worth of reference cells,
#: |reference pool| / |calibration conditions| = 4050 / 30.
K_APRIORI = 135
W_APRIORI = 1.0

#: Pooling rules, both label-free. `cells` estimates mean and spread directly from the K nearest
#: reference cells; `mix` pools the profiles of the conditions those cells belong to, weighted by
#: how many each contributes. The first is simpler, the second estimates the spread on far more
#: cells; which is better is an empirical question this run answers.
POOLING = ("cells", "mix")
POOLING_APRIORI = "mix"

#: Frozen from v2: ties in the arbitration metric keep the anchor.
TIE_TOL_NIQE = 1e-12
TIE_TOL_RESIDUAL = 0.0

ARMS_DEPLOYABLE = ("fixed", "hard", "anchored_niqe",
                   "anchored_residual_nested", "anchored_residual_k135")
ARMS_DIAGNOSTIC = ("anchored_residual_oracle_profile", "pair_oracle", "global_oracle")

N_BOOT = D.N_BOOT
BOOTSTRAP_SEED = D.BOOTSTRAP_SEED


def protocol(manifest_hash: str) -> dict:
    p = {
        "protocol_name": PROTOCOL_NAME, "protocol_version": PROTOCOL_VERSION,
        "benchmark_manifest_hash": manifest_hash,
        "question": ("does residual-consistency arbitration beat NIQE on the binary hard-vs-fixed "
                     "decision of the anchored arm"),
        "criterion": ("standardized Euclidean distance of the residual's Z13 to a pooled profile of "
                      "true noise fields, plus a leakage term, both in units of the spread a "
                      "correct residual shows across content"),
        "descriptor_deviations": [
            "the field is evaluated at field + 128 (a no-op: every coordinate either differences "
            "or de-means, verified to machine precision; kept as a guard)",
            "sig_slope is recomputed by binning the field against a separate intensity image - the "
            "clean image on the reference side, the candidate's own estimate on the query side - "
            "because a noise field has a flat local mean and the coordinate degenerates"],
        "k_grid": list(K_GRID), "w_grid": list(W_GRID), "pooling": list(POOLING),
        "k_apriori": K_APRIORI, "w_apriori": W_APRIORI, "pooling_apriori": POOLING_APRIORI,
        "selection": ("nested: inner leave-one-domain-out over the nine training domains of each "
                      "outer fold selects (K, w, pooling) by mean inner gain over hard; the "
                      "held-out domain is scored with that selection and played no part in it"),
        "tie_rule": "ties keep fixed, the anchor",
        "tie_tol": {"niqe": TIE_TOL_NIQE, "residual": TIE_TOL_RESIDUAL},
        "arms_deployable": list(ARMS_DEPLOYABLE), "arms_diagnostic": list(ARMS_DIAGNOSTIC),
        "aggregation": "family-macro over the ten primitive families, as in b2v3_analysis",
        "resampling": {"unit": "content domain", "n_boot": N_BOOT, "seed": BOOTSTRAP_SEED,
                       "paired": True},
        "primary_contrast": "anchored_residual_nested - anchored_niqe, family-macro, paired",
        "caching": ("per-cell descriptors, never aggregates: any K, weight, pooling rule, metric or "
                    "abstention rule is recomputable without a denoiser"),
        "prohibited_after_freeze": [
            "choosing K, w or the pooling rule on the outer folds",
            "reporting a diagnostic arm as deployable",
            "changing the tie rule or the anchor",
            "changing the candidate set or the benchmark manifest"],
    }
    p["protocol_hash"] = hashlib.sha256(
        json.dumps(p, sort_keys=True, default=str).encode()).hexdigest()
    return p


# ------------------------------------------------------------------ folds and tables
def fold_tables(P, Z13, meta, split, train_domains, query_domain, toolbox_idx):
    """One calibration set: references, queries, the retrieved condition, and hard/fixed per toolbox.

    `train_domains` is whatever set of content domains is allowed to calibrate - the nine of an
    outer fold, or the eight of an inner one. Nothing else changes between the two cases, which is
    what makes the nesting honest.
    """
    role = meta["split"][split]
    train = np.isin(meta["domain"], list(train_domains))
    ref_i = np.flatnonzero((role == "calibration") & (meta["half"] == "calibration") & train)
    qry_i = np.flatnonzero((role == "test") & (meta["half"] == "test")
                           & (meta["domain"] == query_domain))
    if len(ref_i) == 0 or len(qry_i) == 0:
        return None
    from noisefp import b2v3_analysis as A
    ref_cond = meta["condition"][ref_i]
    nn = A.nearest_reference(Z13, ref_i, qry_i)
    retrieved = ref_cond[nn]
    tables = {}
    for tb, idx in toolbox_idx.items():
        Pc = P[:, idx]
        best = {c: int(Pc[ref_i[ref_cond == c]].mean(0).argmax())
                for c in sorted(set(ref_cond.tolist()))}
        fixed = idx[int(Pc[ref_i].mean(0).argmax())]
        hard = np.array([idx[best[c]] for c in retrieved])
        tables[tb] = (hard, int(fixed))
    return {"ref_i": ref_i, "qry_i": qry_i, "retrieved": retrieved,
            "nn_order_needed": True, "tables": tables}


def enumerate_configurations(P, Z13, meta, toolbox_idx, domains, nested=True):
    """Every (calibration set, query domain) the analysis will ever evaluate.

    Outer: leave one domain out. Inner: leave a second domain out of the remaining nine. The inner
    configurations are enumerated here so the generation stage produces the descriptors they need -
    a nested selection that had to fall back on outer-fold candidates would not be nested at all.
    """
    cfgs = []
    for t in domains:
        train = [d for d in domains if d != t]
        for split in D.SPLIT_ORDER:
            cfgs.append({"kind": "outer", "outer": t, "inner": None, "split": split,
                         "train": tuple(train), "query": t})
            if nested:
                for u in train:
                    cfgs.append({"kind": "inner", "outer": t, "inner": u, "split": split,
                                 "train": tuple(d for d in train if d != u), "query": u})
    return cfgs


def required_pairs(P, Z13, meta, toolbox_idx, domains, nested=True, progress=None):
    """{(row index, candidate index)} the generation stage must produce. Deterministic."""
    need = set()
    cfgs = enumerate_configurations(P, Z13, meta, toolbox_idx, domains, nested)
    for k, c in enumerate(cfgs):
        ft = fold_tables(P, Z13, meta, c["split"], c["train"], c["query"], toolbox_idx)
        if ft is None:
            continue
        for tb, (hard, fixed) in ft["tables"].items():
            for q, h in zip(ft["qry_i"], hard):
                need.add((int(q), int(h)))
                need.add((int(q), int(fixed)))
        if progress is not None and (k + 1) % 50 == 0:
            progress(k + 1, len(cfgs), len(need))
    return need


# ------------------------------------------------------------------ profiles, label-free
def pool_components(mu, sd, lm, ls, n, weights):
    """Mixture of condition profiles. Law of total variance, so disagreement widens the spread."""
    w = np.asarray(weights, float)
    w = w / w.sum()
    m = (w[:, None] * mu).sum(0)
    v = (w[:, None] * (sd ** 2 + mu ** 2)).sum(0) - m ** 2
    a = float((w * lm).sum())
    b = float((w * (ls ** 2 + lm ** 2)).sum() - a ** 2)
    return {"mu": m, "sd": np.sqrt(np.maximum(v, 1e-18)),
            "leak_mu": a, "leak_sd": float(max(np.sqrt(max(b, 0.0)), 1e-3)),
            "n": int(np.asarray(n).sum())}


def profile_from_cells(desc, leak):
    """Mean and spread taken directly from a set of reference cells."""
    A_ = np.asarray(desc, float)
    sd = A_.std(0)
    lk = np.asarray(leak, float)
    return {"mu": A_.mean(0), "sd": np.where(sd < 1e-9, 1.0, sd),
            "leak_mu": float(lk.mean()), "leak_sd": float(max(lk.std(), 1e-3)), "n": len(A_)}


def neighbour_order(Z13, ref_i, qry_i):
    """Reference cells ordered by the ROUTER's own standardized distance. Computed once per fold."""
    R_ = Z13[ref_i]
    mu, sd = R_.mean(0), R_.std(0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    Rs = (R_ - mu) / sd
    Q = (Z13[qry_i] - mu) / sd
    rr = (Rs ** 2).sum(1)
    out = np.empty((len(Q), len(ref_i)), dtype=np.int32)
    for i in range(0, len(Q), 256):
        q = Q[i:i + 256]
        d = (q ** 2).sum(1)[:, None] - 2 * q @ Rs.T + rr[None]
        out[i:i + 256] = np.argsort(d, axis=1)
    return out                      # positions into ref_i, nearest first


def score_pair(desc_h, leak_h, desc_f, leak_f, prof, w):
    """The two scores of step 7. Lower is better."""
    def s(v, l):
        return float(np.sqrt((((v - prof["mu"]) / prof["sd"]) ** 2).sum())
                     + (w * abs(l - prof["leak_mu"]) / prof["leak_sd"] if w else 0.0))
    return s(desc_h, leak_h), s(desc_f, leak_f)
