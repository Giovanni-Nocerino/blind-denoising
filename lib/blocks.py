"""Where the gain comes from, and what it is worth against methods that run every candidate.

decomposition()   the 26 held-out conditions cut two ways at once - primitive against mixture,
                  impulse against everything else. The question it answers is the one that matters
                  for the paper's honesty: is the average carried by one noise class?
per_family()      the same by degradation family, beside the headroom each family offers.
concentration()   how much of each pool's gain sits on the three impulse and banding
                  conditions, and what is left on the other 23.
per_condition()   one row per held-out condition. Not a paper table; the material for the figures
                  and the answer to a reviewer who asks about a specific corruption.
arms()            the router against every reference-free proxy and MC-SURE, at 1 call against K.
sure_rho()        where SURE is right and where it is anti-correlated, per condition.

Every gain is a mean over cells against the calibration-fixed candidate and every interval comes
from stats.boot, so a subset table and the headline table are the same estimator on different
conditions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import loaders as L
import stats as S


def _novel(D):
    return [str(D["conds"][i]) for i in D["novel"]]


def _arms3(D, tb):
    """(fixed, routed, oracle) on the 26 held-out conditions, as (n_dom, n_img, n_cond)."""
    return L.routing_psnr(D, tb)


def _subset(fixed, routed, oracle, mask, n_boot=S.N_BOOT):
    """Gain and headroom on a subset of the held-out conditions, with paired intervals."""
    g = np.stack([routed[:, :, mask] - fixed[:, :, mask],
                  oracle[:, :, mask] - fixed[:, :, mask]], -1)
    point, draws = S.boot(g, n_boot=n_boot)
    lo, hi = S.ci(draws[:, 0])
    hlo, hhi = S.ci(draws[:, 1])
    d = draws[:, 0] - draws[:, 1]
    return dict(n_conditions=int(mask.sum()), gain=float(point[0]), lo=lo, hi=hi,
                headroom=float(point[1]), headroom_lo=hlo, headroom_hi=hhi,
                recovered=float(point[0] / point[1]) if point[1] else np.nan,
                fixed_psnr=float(fixed[:, :, mask].mean()),
                routed_psnr=float(routed[:, :, mask].mean()),
                equals_oracle=float((routed[:, :, mask] >= oracle[:, :, mask] - 1e-9).mean()),
                gain_below_headroom=bool(S.ci(d)[1] < 0))


def block_masks(D):
    """The four blocks of the held-out suite, and the two margins, over the 26 conditions."""
    novel = _novel(D)
    imp = L.has_impulse(novel)
    mix = L.is_mixture(novel)
    return {"primitives, no impulse": (~mix) & (~imp),
            "primitives, impulse": (~mix) & imp,
            "mixtures, no impulse": mix & (~imp),
            "mixtures, impulse": mix & imp,
            "all, no impulse": ~imp,
            "all 26 held-out": np.ones(len(novel), bool)}


def decomposition(D, n_boot=S.N_BOOT):
    """The block table, per pool. The four disjoint blocks plus the two declared margins."""
    rows = []
    for tb in D["toolboxes"]:
        f, r, o = _arms3(D, tb)
        for name, m in block_masks(D).items():
            if m.sum() == 0:
                continue
            rows.append(dict(pool=tb, block=name, **_subset(f, r, o, m, n_boot)))
    return pd.DataFrame(rows)


def per_family(D, n_boot=S.N_BOOT):
    """Gain and headroom by degradation family, over the held-out conditions of that family."""
    novel = _novel(D)
    fam = L.family_of(novel)
    rows = []
    for tb in D["toolboxes"]:
        f, r, o = _arms3(D, tb)
        for name in sorted(set(fam)):
            m = fam == name
            rows.append(dict(pool=tb, family=name, **_subset(f, r, o, m, n_boot)))
    return pd.DataFrame(rows)


def concentration(D, n_boot=S.N_BOOT):
    """How much of each pool's gain sits on the impulse and banding conditions.

    `per_family` gives one row per family. The text also needs the split of the total between the
    three impulse and banding conditions and the other 23, which no family row carries. The point
    estimate could be recovered from the family table, since the cell mean is linear in the
    conditions, but the INTERVAL could not: family draws share domains and photograph identities,
    so the subset has to be resampled jointly. Same estimator, units, replicates and seed as
    everywhere else; only the mask changes.

    `contribution` is the subset's share of the pool's total, gain x n_subset / 26, so the three
    rows of a pool read as a decomposition rather than as three unrelated averages.
    """
    novel = _novel(D)
    ib = np.isin(L.family_of(novel), ["impulse", "banding"])
    rows = []
    for tb in D["toolboxes"]:
        f, r, o = _arms3(D, tb)
        for name, m in (("all 26 held-out", np.ones(len(novel), bool)),
                        ("impulse and banding", ib), ("the other 23", ~ib)):
            s = _subset(f, r, o, m, n_boot)
            rows.append(dict(pool=tb, pool_label=L.POOL_LABEL[tb], subset=name,
                             contribution=s["gain"] * m.sum() / len(novel), **s))
    return pd.DataFrame(rows)


def per_condition(D, n_boot=2000):
    """One row per held-out condition: gain, headroom, and how often the router is exactly right."""
    novel = _novel(D)
    fam = L.family_of(novel)
    imp = L.has_impulse(novel)
    rows = []
    for tb in D["toolboxes"]:
        f, r, o = _arms3(D, tb)
        for k, c in enumerate(novel):
            m = np.zeros(len(novel), bool); m[k] = True
            rows.append(dict(pool=tb, condition=c, family=fam[k], has_impulse=bool(imp[k]),
                             is_mixture=bool(L.is_mixture([c])[0]),
                             **_subset(f, r, o, m, n_boot)))
    return pd.DataFrame(rows)


def selection(D):
    """How often each candidate is chosen by the router, and by the oracle, per pool."""
    rows = []
    for tb in D["toolboxes"]:
        P, names = D["P"][tb]
        nd, ni, nc = D["Z"].shape[0], D["Z"].shape[2], len(D["novel"])
        routed_sel, oracle_sel, fixed_names = [], [], []
        for td in range(nd):
            fo = L.fold(D, tb, td)
            routed_sel.append(fo["hard"])
            oracle_sel.append(fo["Pq"].argmax(1))
            fixed_names.append(fo["fixed_name"])
        routed_sel = np.concatenate(routed_sel); oracle_sel = np.concatenate(oracle_sel)
        for k, nm in enumerate(names):
            rows.append(dict(pool=tb, candidate=nm,
                             routed_share=float((routed_sel == k).mean()),
                             oracle_share=float((oracle_sel == k).mean()),
                             folds_as_calibration_fixed=int(sum(x == nm for x in fixed_names))))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ reference-free arms
METRIC_LABEL = {"niqe": "NIQE", "brisque": "BRISQUE", "topiq_nr": "TOPIQ", "musiq": "MUSIQ",
                "clipiqa+": "CLIP-IQA+", "arniqa": "ARNIQA", "sure": "MC-SURE"}
METRIC_ORDER = ["niqe", "brisque", "topiq_nr", "musiq", "clipiqa+", "arniqa", "sure"]


def arms(D, tb, nr, n_boot=S.N_BOOT):
    """The arm table for one pool: 0 calls, 1 call, K calls, 2K calls, and the ceiling.

    `nr` is loaders.load_nr_scores(...) for this pool, or None. The reference-free tensors are
    checked against the frozen PSNR before they are allowed to select anything: a proxy indexed on
    a different candidate order would silently produce a plausible, wrong table.
    """
    fixed, routed, oracle = _arms3(D, tb)
    values = {"calibration-fixed": fixed, "Z13 1-NN routing": routed}
    calls = {"calibration-fixed": "0", "Z13 1-NN routing": "1", "oracle": "K (needs the truth)"}

    if nr is not None:
        P, names = D["P"][tb]
        if nr["names"] != list(names):
            raise RuntimeError(f"{tb}: the reference-free tensor lists candidates in another order")
        if [str(c) for c in nr["conditions"]] != _novel(D):
            raise RuntimeError(f"{tb}: the reference-free tensor is on other conditions")
        Pn = nr["PSNR"].transpose(0, 2, 1, 3)                     # (dom, img, cond, K)
        Pf = P[:, D["novel"]].transpose(0, 2, 1, 3)
        drift = float(np.abs(Pn - Pf).max())
        if drift > 0.05:
            raise RuntimeError(f"{tb}: rescored PSNR differs from the frozen tensor by {drift:.3f} dB")
        for k in [m for m in METRIC_ORDER if m in nr["S"]]:
            s = nr["S"][k].transpose(0, 2, 1, 3)
            sel = s.argmin(-1) if nr["lower_better"][k] else s.argmax(-1)
            values[METRIC_LABEL[k]] = np.take_along_axis(Pf, sel[..., None], -1)[..., 0]
            calls[METRIC_LABEL[k]] = "2K" if k == "sure" else "K"
    values["oracle"] = oracle
    T = S.compare(values, calls=calls, n_boot=n_boot)
    T.insert(0, "pool", tb)
    T.attrs["psnr_drift_db"] = drift if nr is not None else np.nan
    return T


def sure_rho(D, tb, nr):
    """Rank correlation between -SURE and PSNR across the candidates, per held-out condition.

    SURE estimates the risk we rank by, so where its assumptions hold it should order the
    candidates as PSNR does. The point of the table is the conditions where it orders them
    backwards - which are exactly the ones its Gaussian, signal-independent premise excludes.
    """
    from scipy.stats import spearmanr
    if nr is None or "sure" not in nr["S"]:
        return None
    P, _ = D["P"][tb]
    Pn = P[:, D["novel"]]                                          # (dom, cond, img, K)
    Su = nr["S"]["sure"]
    novel = _novel(D)
    rows = []
    for c in range(len(novel)):
        r = [spearmanr(-Su[d, c, i], Pn[d, c, i]).statistic
             for d in range(Pn.shape[0]) for i in range(Pn.shape[2])]
        r = np.array([x for x in r if np.isfinite(x)])
        rows.append(dict(pool=tb, condition=novel[c], family=L.family_of([novel[c]])[0],
                         rho_sure_psnr=float(r.mean()), rho_lo=float(np.percentile(r, 2.5)),
                         rho_hi=float(np.percentile(r, 97.5)), n=len(r)))
    return pd.DataFrame(rows)


def nr_on_noisy(D, nr):
    """What the reference-free metrics say about the corrupted image itself, per condition.

    Reported because a reviewer will ask whether these metrics see noise at all: they do, and that
    is why running them on every candidate output is a fair comparison rather than a straw man.
    """
    if nr is None or not nr.get("noisy"):
        return None
    novel = _novel(D)
    rows = []
    for k, V in nr["noisy"].items():
        for c in range(len(novel)):
            rows.append(dict(pool=nr["pool"], metric=METRIC_LABEL.get(k, k), condition=novel[c],
                             lower_better=bool(nr["lower_better"][k]),
                             score_on_noisy=float(V[:, c].mean())))
    return pd.DataFrame(rows)
