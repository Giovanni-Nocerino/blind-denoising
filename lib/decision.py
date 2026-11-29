"""The claim behind the paper's headline sentence, taken apart.

The sentence is: the descriptor identifies the exact corruption in six images out of ten, and the
preferred denoiser in more than eight. It is the most quotable thing in the paper, so it is also
the claim most in need of careful qualification. This module computes four NESTED questions rather
than one number, because they are not the same claim and only the first two are what the sentence
says:

    A  exact condition        the retrieved reference carries the query's own condition
    B  decision class         the retrieved condition's best candidate is the query condition's
                              best candidate                          <- the 0.83-0.89 number
    D  routing decision       in the routing protocol (14 calibration references, 26 held-out
                              queries), the routed candidate is the best candidate of the query's
                              own condition
    E  per-image optimum      the routed candidate is the best candidate for THIS photograph

B is a statement about the geometry: conditions that call for the same treatment sit together. E is
a statement about a per-image decision and is much harder - a condition's best candidate is not
every photograph's best candidate. Quoting B and letting a reader hear E is the one dishonesty
available here, and the way to avoid it is to print them side by side.

Three baselines, because "88%" alone means nothing without what a blind rule would score:

    chance         1/K, the line the old draft drew. Wrong, and too generous to us: conditions
                   share candidates, so a random retrieval is right far more often than 1/K.
    permuted       permute the condition -> candidate assignment keeping the group sizes and
                   rescore the SAME retrievals. Closed form, and cross-checked against 1000 draws.
    majority       always answer with the most common best candidate - which is what the
                   calibration-fixed baseline does, so its accuracy is a real method's accuracy.

Everything is returned per cell, so `stats.boot` gives every quantity and every difference a paired
interval on the same resampling as the dB tables.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import geometry as G
import loaders as L
import stats as S


# ------------------------------------------------------------------ the two settings
def geometry_setting(D):
    """References from all 40 conditions of the other nine domains; every image is a query.

    Returns retrieved[(dom, cond, img)] and, per pool, the condition -> candidate table of each
    fold. This is the descriptor measurement, not the routing protocol.
    """
    retrieved, hits = G._retrieve(D)
    pref = {}
    for tb in D["toolboxes"]:
        P, _ = D["P"][tb]
        pref[tb] = np.stack([P[[d for d in range(P.shape[0]) if d != td]].mean(axis=(0, 2)).argmax(1)
                             for td in range(P.shape[0])])          # (n_dom, 40)
    return retrieved, pref, hits


def _permutation_expectation(pref_td):
    """P(two distinct conditions share a candidate) under a permutation at fixed group sizes.

    Exact: permuting the assignment leaves the multiset of group sizes alone, so for a != c the
    probability is sum_g n_g (n_g - 1) / (N (N - 1)). No Monte Carlo, and the notebook checks it
    against a thousand draws.
    """
    n = np.bincount(pref_td)
    N = len(pref_td)
    return float((n * (n - 1)).sum() / (N * (N - 1)))


def geometry_table(D, n_boot=S.N_BOOT):
    """A, B and the three baselines, per pool, with paired intervals over the same cells."""
    retrieved, pref, hits = geometry_setting(D)
    nd, ncond, ni = retrieved.shape
    truth = np.arange(ncond)[None, :, None]
    exact = (retrieved == truth)                                     # (dom, cond, img)

    rows = []
    for tb in D["toolboxes"]:
        same, perm_cell, major_cell = np.empty_like(exact), np.empty(exact.shape), np.empty(exact.shape)
        for td in range(nd):
            p = pref[tb][td]
            same[td] = p[retrieved[td]] == p[:, None]
            q = _permutation_expectation(p)
            perm_cell[td] = np.where(exact[td], 1.0, q)
            major_cell[td] = (p[:, None] == np.bincount(p).argmax())
        A = exact.transpose(0, 2, 1).astype(float)                   # (dom, img, cond)
        B = same.transpose(0, 2, 1).astype(float)
        PB = perm_cell.transpose(0, 2, 1)
        MJ = major_cell.transpose(0, 2, 1).astype(float)
        stack = np.stack([A, B, PB, MJ, B - PB, B - MJ, B - A], -1)
        point, draws = S.boot(stack, n_boot=n_boot)
        names = ["A exact condition", "B decision class", "permuted baseline", "majority baseline",
                 "B - permuted", "B - majority", "B - A"]
        for i, nm in enumerate(names):
            lo, hi = S.ci(draws[:, i])
            rows.append(dict(pool=tb, pool_label=L.POOL_LABEL[tb], quantity=nm,
                             value=float(point[i]), lo=lo, hi=hi,
                             significant=not (lo <= 0 <= hi) if nm.startswith("B -") else None,
                             n_candidates=D["P"][tb][0].shape[-1],
                             n_groups=float(np.mean([len(np.unique(pref[tb][t])) for t in range(nd)])),
                             chance_1_over_k=1.0 / D["P"][tb][0].shape[-1]))
    return pd.DataFrame(rows), retrieved, pref, exact


def conditional_table(D, retrieved, pref, exact):
    """The mechanism: when the condition is WRONG, how often is the decision still right?

    This is the sentence the paper actually wants - the errors fall between conditions that share
    a treatment - and it is the conditional probability, not the marginal accuracy.
    """
    nd, ncond, ni = retrieved.shape
    rows = []
    for tb in D["toolboxes"]:
        same = np.empty_like(exact)
        for td in range(nd):
            p = pref[tb][td]
            same[td] = p[retrieved[td]] == p[:, None]
        for label, mask in (("condition retrieved correctly", exact),
                            ("condition retrieved wrongly", ~exact)):
            rows.append(dict(pool=tb, pool_label=L.POOL_LABEL[tb], given=label,
                             share_of_images=float(mask.mean()),
                             decision_correct=float(same[mask].mean())))
    return pd.DataFrame(rows)


def by_condition(D, retrieved, pref, exact):
    """B per condition and per family, so no one has to wonder whether impulse carries it."""
    nd, ncond, ni = retrieved.shape
    conds = [str(c) for c in D["conds"]]
    fam = L.family_of(conds)
    held = np.zeros(ncond, bool); held[D["novel"]] = True
    rows = []
    for tb in D["toolboxes"]:
        same = np.empty_like(exact)
        for td in range(nd):
            p = pref[tb][td]
            same[td] = p[retrieved[td]] == p[:, None]
        for c in range(ncond):
            rows.append(dict(pool=tb, pool_label=L.POOL_LABEL[tb], condition=conds[c],
                             family=fam[c], held_out=bool(held[c]),
                             exact_condition=float(exact[:, c].mean()),
                             decision_class=float(same[:, c].mean())))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ the routing setting
def routing_table(D, n_boot=S.N_BOOT):
    """D and E: the same descriptor inside the protocol that actually selects a denoiser.

    D asks whether the routed candidate is the best candidate OF THE QUERY'S CONDITION - the
    condition-level decision, the same notion as B but reached through the 14 calibration
    references instead of all 40. E asks whether it is the best candidate for this photograph.
    The gap between them is not a failure of the descriptor: it is the part of the oracle that no
    condition-level rule can reach, and the paper should say so.
    """
    nd, ni, nc = D["Z"].shape[0], D["Z"].shape[2], len(D["novel"])
    rows = []
    for tb in D["toolboxes"]:
        P, _ = D["P"][tb]
        Dd = np.empty((nd, nc, ni)); E = np.empty_like(Dd); F = np.empty_like(Dd)
        Gg = np.empty_like(Dd); dB = np.empty_like(Dd)
        for td in range(nd):
            f = L.fold(D, tb, td)
            Pq = f["Pq"].reshape(nc, ni, -1)
            routed = f["hard"].reshape(nc, ni)
            # the best candidate of the query's OWN condition, estimated on the training domains
            own = P[f["tr"]][:, D["novel"]].mean(axis=(0, 2)).argmax(1)[:, None]
            Dd[td] = routed == own
            cell_best = Pq.argmax(-1)
            E[td] = routed == cell_best
            F[td] = f["fixed"] == cell_best
            Gg[td] = own == cell_best
            dB[td] = np.take_along_axis(Pq, routed[..., None], -1)[..., 0] - Pq[..., f["fixed"]]
        arms = np.stack([x.transpose(0, 2, 1) for x in (Dd, E, F, Gg)], -1)
        point, draws = S.boot(arms, n_boot=n_boot)
        names = ["D routed = best of own condition", "E routed = best for this photograph",
                 "F calibration-fixed = best for this photograph",
                 "G best-of-own-condition = best for this photograph (the ceiling of any "
                 "condition-level rule)"]
        for i, nm in enumerate(names):
            lo, hi = S.ci(draws[:, i])
            rows.append(dict(pool=tb, pool_label=L.POOL_LABEL[tb], quantity=nm,
                             value=float(point[i]), lo=lo, hi=hi))
        # what a wrong condition-level decision costs, in dB
        wrong = ~Dd.astype(bool)
        rows.append(dict(pool=tb, pool_label=L.POOL_LABEL[tb],
                         quantity="mean dB gain when D is right", value=float(dB[~wrong].mean()),
                         lo=np.nan, hi=np.nan))
        rows.append(dict(pool=tb, pool_label=L.POOL_LABEL[tb],
                         quantity="mean dB gain when D is wrong", value=float(dB[wrong].mean()),
                         lo=np.nan, hi=np.nan))
        rows.append(dict(pool=tb, pool_label=L.POOL_LABEL[tb],
                         quantity="share of cells where D is wrong", value=float(wrong.mean()),
                         lo=np.nan, hi=np.nan))
    return pd.DataFrame(rows)
