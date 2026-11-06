"""Which of the thirteen statistics carry the routing decision? A diagnostic ablation of D13.

    python tools/ablation_d13.py            # from the bundle root or from tools/

POST-FREEZE ANALYSIS, declared as such. It was written on 6 November 2026, after the ICLR 2027
reviews asked which statistics matter (reviewer eBVG, questions 1 and 2). Nothing in the frozen
protocol changes: same tensors, same leave-one-domain-out folds, same 1-NN rule, same cell mean,
same paired bootstrap (stats.boot, 5000 replicates, seed 20260915).

WHAT IT IS NOT. It does not choose a representation. A subset that routes better than D13 here would
have been found by looking at the held-out conditions, which the project's rule forbids:
separability and decision value have moved in opposite directions four times, and the
representation is not chosen by accuracy. A row that beats the full descriptor is reported as a
diagnostic and is not a candidate replacement.

VARIANTS, fixed before the first run. The groups are the six properties of Table 2 in the paper:

    amplitude        marg_var
    marginal law     marg_skew, marg_kurt
    signal dep.      sig_slope
    correlation      spat_rlag01
    radial bands     freq_band0-3
    spectral struct. peak_prom, line_frac, ang_conc, anisotropy

    full             all thirteen (must reproduce the published numbers, checked below)
    drop <group>     the six groups, one removed at a time
    only <group>     each group alone
    drop <coord>     each of the thirteen coordinates, one removed at a time
    pointwise only   the first four (amplitude, marginal law, signal dependence)
    spatial only     the last nine (correlation, bands, structure)

Removing coordinates changes nothing else: standardisation is per coordinate, so each variant is the
same fold with columns removed, and the calibration-fixed baseline, the condition -> candidate
table and the oracle do not depend on the descriptor at all.

QUANTITIES, per pool and variant:

    gain             routing gain over calibration-fixed on the 26 held-out conditions, with the
                     paired interval
    vs_full          the paired difference against full D13, with its interval
    recovered        gain / oracle gap
    gain_impulse / gain_non_impulse
                     the same gain on the 5 impulse-containing and 21 other held-out conditions
                     (loaders.has_impulse, the corrected mask)
    decision_class   the share of images whose 1-NN, over all 40 conditions of the other nine domains,
                     has the same best candidate (the 0.83-0.89 quantity), with its paired
                     difference against full
    exact_condition  the share whose 1-NN carries their own condition (the 0.60 quantity)

Writes csv/ablation_d13.csv and csv/ablation_d13_family.csv (with the matching tables/*.tex).
"""
from __future__ import annotations

import os, sys, time
import numpy as np
import pandas as pd

FINAL = os.path.abspath("..") if os.path.isdir(os.path.join("..", "lib")) else os.getcwd()
os.chdir(FINAL); sys.path.insert(0, os.path.join(FINAL, "lib"))

import loaders as L
import stats as S
import geometry as G
from d13_final import NAMES13

POOLS = ("classical_11", "specialists_14", "sota_8", "mixed_best_18")

GROUPS = {
    "amplitude":       ["marg_var"],
    "marginal law":    ["marg_skew", "marg_kurt"],
    "signal dep.":     ["sig_slope"],
    "correlation":     ["spat_rlag01"],
    "radial bands":    ["freq_band0", "freq_band1", "freq_band2", "freq_band3"],
    "spectral struct.": ["peak_prom", "line_frac", "ang_conc", "anisotropy"],
}

#: Published values the full row must reproduce (csv/main_routing.csv, csv/decision_geometry.csv).
PUBLISHED_GAIN = {"classical_11": 1.3634517756881428, "specialists_14": 1.5772829581195444,
                  "sota_8": 0.14239858933676872, "mixed_best_18": 0.9857558722818381}
PUBLISHED_EXACT = 0.600

t0 = time.time()
def log(m): print(f"[{time.time() - t0:6.1f}s] {m}", flush=True)


def variants():
    """(kind, label, coordinate indices), in the declared order."""
    idx = {n: i for i, n in enumerate(NAMES13)}
    for names in GROUPS.values():
        missing = [n for n in names if n not in idx]
        if missing: raise KeyError(f"unknown coordinates {missing}")
    if sorted(sum(GROUPS.values(), [])) != sorted(NAMES13):
        raise RuntimeError("the six groups do not partition the thirteen coordinates")
    out = [("full", "full D13", list(range(13)))]
    for g, names in GROUPS.items():
        out.append(("drop group", f"drop {g}", [i for n, i in idx.items() if n not in names]))
    for g, names in GROUPS.items():
        out.append(("only group", f"only {g}", sorted(idx[n] for n in names)))
    for n, i in idx.items():
        out.append(("drop coordinate", f"drop {n}", [j for j in range(13) if j != i]))
    pw = sorted(idx[n] for g in ("amplitude", "marginal law", "signal dep.") for n in GROUPS[g])
    out.append(("block", "pointwise only", pw))
    out.append(("block", "spatial only", [j for j in range(13) if j not in pw]))
    return out


def main():
    D = L.load_discrete()
    if list(D["coord_names"]) != list(NAMES13):
        raise RuntimeError("descriptor column order differs from NAMES13")
    novel_conds = [D["conds"][i] for i in D["novel"]]
    imp = np.asarray(L.has_impulse(novel_conds), bool)
    fam = np.asarray(L.family_of(novel_conds))
    if imp.sum() != 5:
        raise RuntimeError(f"expected 5 impulse-containing held-out conditions, got {imp.sum()}")
    V = variants()
    log(f"{len(V)} variants x {len(POOLS)} pools")

    # ---- the descriptor-only part: 1-NN over all 40 conditions, once per variant
    retrieved = {}
    for kind, lab, cols in V:
        retrieved[lab], _ = G._retrieve(dict(D, Z=D["Z"][..., cols]))
    log("retrieval done")
    truth = np.arange(len(D["conds"]))[None, :, None]

    rows, fam_rows = [], []
    for tb in POOLS:
        P, _ = D["P"][tb]
        nd = P.shape[0]
        pref = np.stack([P[[d for d in range(nd) if d != td]].mean(axis=(0, 2)).argmax(1)
                         for td in range(nd)])                                     # (n_dom, 40)

        routed = []
        for kind, lab, cols in V:
            fixed, r, oracle = L.routing_psnr(dict(D, Z=D["Z"][..., cols]), tb)
            routed.append(r)
        R = np.stack(routed, -1)                                                   # (dom, img, cond, V)
        head = (oracle - fixed)[..., None]
        G_all = np.concatenate([R - fixed[..., None], head], -1)

        point, draws = S.boot(G_all)
        pi, di = S.boot(G_all[:, :, imp])
        pn, dn = S.boot(G_all[:, :, ~imp])

        # decision-class and exact-condition retrieval, per cell, paired across variants
        Bs, As = [], []
        for kind, lab, cols in V:
            ret = retrieved[lab]
            same = np.stack([pref[td][ret[td]] == pref[td][:, None] for td in range(nd)])
            Bs.append(same.transpose(0, 2, 1)); As.append((ret == truth).transpose(0, 2, 1))
        BA = np.stack(Bs + As, -1).astype(float)
        pba, dba = S.boot(BA)
        nv = len(V)

        if abs(point[0] - PUBLISHED_GAIN[tb]) > 1e-9:
            raise RuntimeError(f"{tb}: full D13 gives {point[0]:.6f}, published {PUBLISHED_GAIN[tb]:.6f}")
        if abs(pba[nv] - PUBLISHED_EXACT) > 5e-4:
            raise RuntimeError(f"full D13 exact retrieval {pba[nv]:.4f}, published {PUBLISHED_EXACT}")

        for v, (kind, lab, cols) in enumerate(V):
            lo, hi = S.ci(draws[:, v])
            d = draws[:, v] - draws[:, 0]; dlo, dhi = S.ci(d)
            dB = dba[:, v] - dba[:, 0]; bdlo, bdhi = S.ci(dB)
            blo, bhi = S.ci(dba[:, v])
            rows.append(dict(
                pool=tb, pool_label=L.POOL_LABEL[tb], kind=kind, variant=lab, n_coords=len(cols),
                coords=" ".join(NAMES13[c] for c in cols),
                gain=float(point[v]), lo=lo, hi=hi,
                vs_full=float(point[v] - point[0]), vs_full_lo=dlo, vs_full_hi=dhi,
                vs_full_sig=not (dlo <= 0 <= dhi),
                recovered=float(point[v] / point[-1]),
                gain_impulse=float(pi[v]), gain_non_impulse=float(pn[v]),
                non_impulse_lo=S.ci(dn[:, v])[0], non_impulse_hi=S.ci(dn[:, v])[1],
                decision_class=float(pba[v]), decision_lo=blo, decision_hi=bhi,
                decision_vs_full=float(pba[v] - pba[0]), decision_vs_full_lo=bdlo,
                decision_vs_full_hi=bdhi,
                exact_condition=float(pba[nv + v]),
                oracle_gap=float(point[-1])))

        for f in sorted(set(fam)):
            m = fam == f
            pf = G_all[:, :, m].mean(axis=(0, 1, 2))
            for v, (kind, lab, cols) in enumerate(V):
                if kind not in ("full", "drop group", "only group", "block"): continue
                fam_rows.append(dict(pool=tb, pool_label=L.POOL_LABEL[tb], family=f,
                                     n_conditions=int(m.sum()), variant=lab,
                                     gain=float(pf[v]), vs_full=float(pf[v] - pf[0]),
                                     oracle_gap=float(pf[-1])))
        log(f"{L.POOL_LABEL[tb]}: full {point[0]:+.3f} dB reproduces the published value")

    out = pd.DataFrame(rows)
    S.write(out, "ablation_d13")
    S.write(pd.DataFrame(fam_rows), "ablation_d13_family")
    log("wrote csv/ablation_d13.csv and csv/ablation_d13_family.csv")


if __name__ == "__main__":
    main()
