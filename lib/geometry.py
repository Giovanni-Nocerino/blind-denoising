"""What the descriptor space does, measured before any routing outcome.

Three questions, kept apart because they answer three different objections.

    retrieval()     does 1-NN find the condition, and does it find the DECISION? The chance line
                    for the second question is not 1/K: several conditions share a best candidate,
                    so a retrieval lands in the right group more often than in the right condition
                    by construction. The honest baseline permutes the condition -> candidate
                    assignment keeping the group sizes and rescores the SAME retrievals.
    substitution()  is descriptor distance informative about the dB cost of serving one condition
                    with another's denoiser? Reported with and without the pairs that share a
                    candidate and whose cost is therefore zero by construction.
    spread()        do the images of one condition occupy one region, or several? If they spread,
                    a centroid cannot represent the condition and retrieving individual references
                    is a design decision rather than a detail. Measured, and then paid off by
                    routing on centroids and comparing.

All three use the frozen protocol: references from the other nine content domains, standardisation
fitted on those, the held-out domain contributing only queries.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import stats as S


# ------------------------------------------------------------------ 1-NN retrieval
def _retrieve(D):
    """Nearest reference condition of every image, over all 40 conditions. -> (n_dom, 40, 30)."""
    Z = D["Z"]
    n_dom, n_cond, n_img, _ = Z.shape
    out = np.empty((n_dom, n_cond, n_img), int)
    rank_hits = np.zeros(3)
    for td in range(n_dom):
        tr = np.array([d for d in range(n_dom) if d != td])
        A = Z[tr]
        flat = A.reshape(-1, A.shape[-1]); mu, sd = flat.mean(0), flat.std(0)
        sd = np.where(sd == 0, 1.0, sd)
        refs = ((A - mu) / sd).transpose(1, 0, 2, 3).reshape(-1, A.shape[-1])
        ref_cond = np.repeat(np.arange(n_cond), len(tr) * n_img)
        Q = (Z[td].reshape(-1, Z.shape[-1]) - mu) / sd
        d2 = ((Q[:, None] - refs[None]) ** 2).sum(-1)
        per_cond = np.stack([d2[:, ref_cond == c].min(1) for c in range(n_cond)], 1)
        order = np.argsort(per_cond, 1)
        truth = np.repeat(np.arange(n_cond), n_img)
        rank_hits[0] += (order[:, 0] == truth).sum()
        rank_hits[1] += (order[:, :3] == truth[:, None]).any(1).sum()
        rank_hits[2] += len(truth)
        out[td] = order[:, 0].reshape(n_cond, n_img)
    return out, rank_hits


def _counts(retrieved, n_cond):
    """Per fold, the 40x40 table of (true condition, retrieved condition) counts.

    Everything downstream - the accuracy, and a thousand permutations of it - is a contraction of
    this table, so a permutation costs 1600 operations instead of a rescan of 12,000 retrievals.
    """
    n_dom, _, n_img = retrieved.shape
    C = np.zeros((n_dom, n_cond, n_cond))
    for td in range(n_dom):
        for c in range(n_cond):
            np.add.at(C[td, c], retrieved[td, c], 1)
    return C


def retrieval(D, n_perm: int = 1000, seed: int = 20260919):
    """Exact-condition and decision-class retrieval, with the permutation baseline per pool."""
    Z = D["Z"]
    n_dom, n_cond, n_img, _ = Z.shape
    retrieved, hits = _retrieve(D)
    C = _counts(retrieved, n_cond)
    rng = np.random.default_rng(seed)
    perms = np.stack([rng.permutation(n_cond) for _ in range(n_perm)])

    rows = [dict(quantity="exact condition, 1-NN, 40-way", pool="", value=hits[0] / hits[2],
                 chance=1 / n_cond, n=int(hits[2])),
            dict(quantity="exact condition, top-3", pool="", value=hits[1] / hits[2],
                 chance=3 / n_cond, n=int(hits[2]))]

    for tb in D["toolboxes"]:
        P, names = D["P"][tb]
        acc, perm_acc, n_cls, maj = 0.0, np.zeros(n_perm), [], []
        for td in range(n_dom):
            tr = np.array([d for d in range(n_dom) if d != td])
            pref = P[tr].mean(axis=(0, 2)).argmax(1)               # condition -> candidate column
            same = (pref[:, None] == pref[None, :]).astype(float)  # (true, retrieved)
            acc += float((C[td] * same).sum())
            for k in range(n_perm):
                q = pref[perms[k]]
                perm_acc[k] += float((C[td] * (q[:, None] == q[None, :])).sum())
            n_cls.append(len(np.unique(pref)))
            maj.append(np.bincount(pref).max() / len(pref))
        tot = C.sum()
        lo, hi = S.ci(perm_acc / tot)
        rows.append(dict(quantity="decision class, 1-NN", pool=tb, value=acc / tot,
                         chance=float(np.mean(1 / np.array(n_cls))),
                         permuted=float((perm_acc / tot).mean()), permuted_lo=lo, permuted_hi=hi,
                         excess=float(acc / tot - (perm_acc / tot).mean()),
                         n_classes=float(np.mean(n_cls)), majority_share=float(np.mean(maj)),
                         n_candidates=P.shape[-1], n=int(tot)))
    return pd.DataFrame(rows), retrieved


# ------------------------------------------------------------------ distance against dB cost
def _centroids(D):
    """Condition centroids and the global scale, both over all ten domains (a descriptive view,
    not a fold quantity: nothing is fitted here and no routing decision depends on it)."""
    Z = D["Z"]
    cen = Z.mean(axis=(0, 2))
    s = Z.reshape(-1, Z.shape[-1]).std(0)
    return cen, np.where(s == 0, 1.0, s)


def substitution(D):
    """The 1560 ordered pairs per pool, and the rank correlation with and without zero-cost pairs."""
    from scipy.stats import spearmanr
    conds = D["conds"]; n_cond = len(conds)
    cen, s = _centroids(D)
    dist = np.sqrt((((cen[:, None] - cen[None]) / s) ** 2).sum(-1))
    iu = ~np.eye(n_cond, dtype=bool)

    pairs, summary = [], []
    for tb in D["toolboxes"]:
        P, _ = D["P"][tb]
        M = P.mean(axis=(0, 2))                                    # (40, K)
        pref = M.argmax(1); best = M.max(1)
        cost = best[:, None] - M[np.arange(n_cond)[:, None], pref[None, :]]
        shared = pref[:, None] == pref[None, :]
        r_all, p_all = spearmanr(dist[iu], cost[iu])
        nz = iu & (cost > 1e-9)
        r_nz, p_nz = spearmanr(dist[nz], cost[nz])
        summary.append(dict(pool=tb, rho_all_pairs=r_all, p_all=p_all, n_all=int(iu.sum()),
                            rho_nonzero=r_nz, p_nonzero=p_nz, n_nonzero=int(nz.sum()),
                            zero_cost_share=float((iu & shared).sum() / iu.sum()),
                            mean_cost_db=float(cost[iu].mean())))
        i, j = np.where(iu)
        pairs.append(pd.DataFrame(dict(pool=tb, condition=[conds[a] for a in i],
                                       served_by=[conds[b] for b in j], distance=dist[i, j],
                                       substitution_db=cost[i, j], shares_candidate=shared[i, j])))
    return pd.concat(pairs, ignore_index=True), pd.DataFrame(summary)


# ------------------------------------------------------------------ spread, and what it costs
def spread(D):
    """Per condition: how far its images sit from their own centroid against the nearest other one."""
    Z = D["Z"]; conds = D["conds"]
    cen, s = _centroids(D)
    X = Z / s; Cn = cen / s
    n_cond = len(conds)
    rows = []
    d = np.sqrt((((X[:, :, :, None, :] - Cn[None, None, None]) ** 2).sum(-1)))   # (dom,cond,img,40)
    nearest = d.argmin(-1)
    for c in range(n_cond):
        own = d[:, c, :, c]
        other = np.delete(d[:, c, :, :], c, axis=-1).min(-1)
        rows.append(dict(condition=conds[c], mean_distance_own_centroid=float(own.mean()),
                         mean_distance_nearest_other=float(other.mean()),
                         ratio=float(own.mean() / other.mean()),
                         share_nearer_to_another=float((nearest[:, c, :] != c).mean())))
    T = pd.DataFrame(rows)
    T.attrs["share_nearer_to_another_overall"] = float(
        np.mean([nearest[:, c, :] != c for c in range(n_cond)]))
    return T


def centroid_routing(D, tb):
    """Routing that retrieves the nearest CONDITION CENTROID instead of the nearest reference.

    Same folds, same standardisation, same condition -> candidate table: the only change is what
    the query is compared against. Returns routed PSNR as (n_dom, n_img, n_cond).
    """
    Z, lib, novel = D["Z"], D["lib"], D["novel"]
    P, _ = D["P"][tb]
    nd, ni, nc = Z.shape[0], Z.shape[2], len(novel)
    out = np.empty((nd, nc, ni))
    for td in range(nd):
        tr = np.array([d for d in range(nd) if d != td])
        A = Z[tr][:, lib]
        flat = A.reshape(-1, A.shape[-1]); mu, sd = flat.mean(0), flat.std(0)
        sd = np.where(sd == 0, 1.0, sd)
        cen = ((A - mu) / sd).mean(axis=(0, 2))                    # (14, 13) one point per condition
        best_for_lib = P[tr][:, lib].mean(axis=(0, 2)).argmax(1)
        Q = (Z[td, novel].reshape(-1, Z.shape[-1]) - mu) / sd
        near = ((Q[:, None] - cen[None]) ** 2).sum(-1).argmin(1)
        sel = best_for_lib[near].reshape(nc, ni)
        Pq = P[td][novel].reshape(nc, ni, -1)
        out[td] = np.take_along_axis(Pq, sel[..., None], -1)[..., 0]
    return out.transpose(0, 2, 1)
