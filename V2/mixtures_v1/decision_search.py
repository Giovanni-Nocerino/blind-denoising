#!/usr/bin/env python3
"""Decision-aware descriptor search on the bank and the mixtures. POST-FREEZE, post hoc (30 Nov 2026).

    python decision_search.py

Search on the cells and PSNR we already have (the statistics are fixed formulas, not
learned; the search only picks which ones). Protection that costs nothing: the search sees only the
five SELECTION domains (references and queries both); the other five domains are the CHECK, routed
against their own references only, and never seen by the search.

Candidates: the 22 library statistics (descriptor/stats_lib.py, results/lib_*.npz) and the 13 D13
coordinates. Objective, fixed before running: mean of three gains over calibration-fixed, pool of 36,
1-NN in the standardised space, leave-one-domain-out inside the domain set:
  singles    bank cells, references of the query's own condition removed (unseen level)
  mix bank   mixtures against the bank alone
  mix cover  mixtures against the bank plus mixture cells of other pairs (LOPO)
Greedy forward from nothing; stop when the best addition gains less than 0.01 dB.
Writes results/decision_search.json and the descriptor variant `dsdec` for the usual scripts.
"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXP = HERE.parent; SUB = EXP.parent / "submission"
sys.path[:0] = [str(HERE), str(SUB / "lib"), str(EXP / "descriptor")]
import mixture_design as MD                                          # noqa: E402
from route_mixtures import load_bank, SENSOR8                         # noqa: E402

T0 = time.time()
def log(m): print(f"[{time.time() - T0:7.1f}s] {m}", flush=True)


class Evaluator:
    """Precomputes everything that does not depend on the chosen columns, per fold."""

    def __init__(self, Fb, Fm, Pb, P, cond, dom, mdom, pi, domains):
        self.Fb, self.Fm = Fb, Fm
        bc = sorted(set(cond)); ci = np.array([bc.index(c) for c in cond])
        self.folds = []
        for d in domains:
            tr = np.isin(dom, domains) & (dom != d); qb = np.where(dom == d)[0]
            trm = np.isin(mdom, domains) & (mdom != d); qm = np.where(mdom == d)[0]
            lb = ci[tr]; lm = pi[trm]
            bb = np.array([Pb[tr][lb == l].mean(0).argmax() for l in range(len(bc))])
            bm = np.array([P[trm][lm == l].mean(0).argmax() for l in range(45)])
            f = int(Pb[tr].mean(0).argmax())
            self.folds.append(dict(tr=np.where(tr)[0], trm=np.where(trm)[0], qb=qb, qm=qm, lb=lb, lm=lm,
                                   sing_cand=Pb[qb][:, bb] - Pb[qb, f][:, None],     # (qb, conds)
                                   own=ci[qb][:, None] == lb[None, :],
                                   mix_b=P[qm][:, bb] - P[qm, f][:, None],
                                   mix_m=P[qm][:, bm] - P[qm, f][:, None],
                                   same_pair=pi[qm][:, None] == lm[None, :]))
        self.s8 = np.isin(np.arange(len(P)), [])  # placeholder

    def __call__(self, cols):
        out = {"singles": [], "mix_bank": [], "mix_cover": []}
        for F in self.folds:
            R = self.Fb[F["tr"]][:, cols]; mu = R.mean(0); sd = R.std(0); sd = np.where(sd < 1e-12, 1, sd)
            Rb = (R - mu) / sd; Rm = (self.Fm[F["trm"]][:, cols] - mu) / sd
            rb2 = (Rb ** 2).sum(1); rm2 = (Rm ** 2).sum(1)
            Q = (self.Fb[F["qb"]][:, cols] - mu) / sd
            D = rb2[None] - 2 * Q @ Rb.T; D[F["own"]] = np.inf
            nb = F["lb"][D.argmin(1)]
            out["singles"].append(F["sing_cand"][np.arange(len(nb)), nb])
            Q = (self.Fm[F["qm"]][:, cols] - mu) / sd
            Db = rb2[None] - 2 * Q @ Rb.T; ib = Db.argmin(1); db = Db[np.arange(len(ib)), ib]
            cb = F["lb"][ib]
            g_b = F["mix_b"][np.arange(len(cb)), cb]
            Dm = rm2[None] - 2 * Q @ Rm.T; Dm[F["same_pair"]] = np.inf
            im = Dm.argmin(1); dm = Dm[np.arange(len(im)), im]; cm = F["lm"][im]
            g_m = np.where(dm < db, F["mix_m"][np.arange(len(cm)), cm], g_b)
            out["mix_bank"].append(g_b); out["mix_cover"].append(g_m)
        r = {k: float(np.concatenate(v).mean()) for k, v in out.items()}
        r["objective"] = (r["singles"] + r["mix_bank"] + r["mix_cover"]) / 3
        return r


def main():
    import stats_lib as SL
    from d13_final import NAMES13
    R = HERE / "results"
    names = SL.NAMES + [f"d13_{n}" for n in NAMES13]
    Pb, Z13, cond, dom = load_bank(MD.UNION36)
    lb, lm = np.load(R / "lib_bank.npz"), np.load(R / "lib_mix.npz")
    Fb = np.concatenate([lb["T"], Z13], 1); Fm = np.concatenate([lm["T"], np.load(R / "desc_d13.npz")["Z"]], 1)
    assert np.isfinite(Fb).all() and np.isfinite(Fm).all()
    P = np.load(R / "mixtures_scores36.npz", allow_pickle=True)["P"]
    m = pd.DataFrame(MD.load_manifest()); pairs = [f"{a}+{b}" for a, b in MD.PAIRS]
    pi = m.pair.map({p: i for i, p in enumerate(pairs)}).values; mdom = m.domain_name.values
    domains = sorted(set(dom))
    SEL, CHK = domains[0::2], domains[1::2]                 # alternate, fixed before running
    log(f"selection domains {SEL}; check domains {CHK}")
    ev = {k: Evaluator(Fb, Fm, Pb, P, cond, dom, mdom, pi, d) for k, d in (("sel", SEL), ("chk", CHK), ("all", domains))}
    idx = {n: i for i, n in enumerate(names)}
    refs = {"D13": [idx[f"d13_{n}"] for n in NAMES13]}
    for k in ("sel", "chk"):
        log(f"{k} D13: {ev[k](refs['D13'])}")
    chosen, best, path = [], -1e9, []
    while True:
        res = sorted(((ev["sel"](chosen + [j])["objective"], j) for j in range(len(names)) if j not in chosen), reverse=True)
        s, j = res[0]
        if s - best < 0.01: break
        chosen.append(j); best = s
        path.append(dict(added=names[j], sel=ev["sel"](chosen), chk=ev["chk"](chosen)))
        log(f"+ {names[j]:16s} sel {s:+.3f} | chk {path[-1]['chk']['objective']:+.3f}")
    cn = [names[j] for j in chosen]
    rows = []
    for lab, cols in (("D13", refs["D13"]), ("chosen", chosen)):
        for k in ("sel", "chk", "all"):
            rows.append(dict(set=lab, domains=k, **ev[k](cols)))
    df = pd.DataFrame(rows); pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))
    json.dump(dict(chosen=cn, path=path, objective="mean of singles (unseen level), mixtures bank, mixtures cover (LOPO)",
                   selection_domains=SEL, check_domains=CHK, written=time.strftime("%Y-%m-%d %H:%M:%S")),
              open(R / "decision_search.json", "w"), indent=2)
    keys_b = np.load(R / "lib_bank.npz")["keys"]
    np.savez(R / "bank_dsdec.npz", keys=keys_b, Z=Fb[:, chosen], names=np.array(cn))
    np.savez(R / "desc_dsdec.npz", row_keys=np.array([r["row_key"] for r in MD.load_manifest()]), Z=Fm[:, chosen],
             manifest_sha256=MD.MANIFEST_SHA.read_text().strip(), names=np.array(cn))
    log(f"chosen {len(cn)}: {cn}")


if __name__ == "__main__":
    main()
