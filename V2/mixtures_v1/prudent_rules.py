#!/usr/bin/env python3
"""Prudent routing rules: chosen on the bank only, then applied ONCE to the mixtures. POST-FREEZE.

    python prudent_rules.py select      # bank only; writes results/prudent_choice.json
    python prudent_rules.py apply       # mixtures, with the frozen choice; refuses without it

Motivation (30 Nov 2026, after seeing the D13 mixture results): on gaussian+correlated the 1-NN
router sends the image to the Gaussian winner (PromptIR), which is brittle to the untreated
correlated component, while the generalist is the oracle. A rule that averages over several
neighbours, or falls back to the calibration-fixed generalist when the neighbours disagree, should
be more robust. To keep this from being tuned on the mixtures, the rule and its parameter are chosen
on the parametric bank alone.

RULES (fixed before any run)
  nn1             the paper's rule: best candidate of the nearest reference's condition
  knn_cell:k      candidate with the best mean PSNR over the k nearest reference CELLS
  knn_vote:k:t    the condition winners of the k nearest references; if the most frequent one
                  holds a share >= t, take it, otherwise take the calibration-fixed candidate
  grid: k in {3, 5, 10, 20, 50, 100}; t in {0.5, 0.7, 0.9}

BANK VALIDATION (selection criterion, fixed before any run)
  Leave-one-domain-AND-condition-out on the 18,000 bank cells: a query from domain d and bank
  condition c is routed against the references of the other nine domains with condition c removed,
  so every query is an unseen level and the rule cannot win by memorising its own condition. The
  rule with the highest mean PSNR over all bank queries is chosen; ties to the simpler rule.
  Reported with the paired bootstrap against nn1 under the same protocol.

APPLY
  Mixtures against the full fold bank (no condition removed: no mixture is in the bank), same
  folds, descriptor D13. Reports gain over fixed and paired difference against nn1, on all 45 pairs,
  the three family strata and the sensor/ISP 8 (post hoc).
"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SUB = HERE.parent.parent / "submission"
sys.path[:0] = [str(HERE), str(SUB / "lib"), str(SUB / "tools")]
import mixture_design as MD                                          # noqa: E402
from route_mixtures import load_bank, stratum, STRATA, SENSOR8        # noqa: E402

KS = (3, 5, 10, 20, 50, 100)
TS = (0.5, 0.7, 0.9)
RULES = ["nn1"] + [f"knn_cell:{k}" for k in KS] + [f"knn_vote:{k}:{t}" for k in KS for t in TS]
CHOICE = HERE / "results" / "prudent_choice.json"
T0 = time.time()
def log(m): print(f"[{time.time() - T0:6.1f}s] {m}", flush=True)


def choose(rule, d2, Pref, lab, cond_best, fixed):
    """d2: (q, r) squared distances (inf = excluded); returns the chosen candidate per query."""
    if rule == "nn1":
        return cond_best[lab[d2.argmin(1)]]
    parts = rule.split(":"); k = int(parts[1])
    nn = np.argpartition(d2, k, axis=1)[:, :k]
    if parts[0] == "knn_cell":
        return Pref[nn].mean(1).argmax(1)
    t = float(parts[2])
    w = cond_best[lab[nn]]                                            # (q, k)
    out = np.empty(len(w), int)
    for i, row in enumerate(w):
        v, c = np.unique(row, return_counts=True)
        out[i] = v[c.argmax()] if c.max() / k >= t else fixed
    return out


def fold(Zb, ci, dom, dn):
    tr = dom != dn
    Rz = Zb[tr]; mu = Rz.mean(0); sd = Rz.std(0); sd = np.where(sd < 1e-12, 1, sd)
    return tr, mu, sd, (Rz - mu) / sd


def boot_gain(G):
    import stats as S
    pt, dr = S.boot(G)
    return pt, np.percentile(dr, 2.5, axis=0), np.percentile(dr, 97.5, axis=0)


def select():
    names = MD.UNION36
    Pb, Zb, cond, dom = load_bank(names)
    conds = sorted(set(cond)); ci = np.array([conds.index(c) for c in cond])
    domains = sorted(set(dom))
    ar = np.arange(len(Pb))
    img = pd.Series([0] * len(Pb))
    keys = pd.DataFrame(dict(dom=dom, cond=cond))
    # photograph index within domain, from the bank key order (assemble keeps image ids)
    cwd = os.getcwd(); os.chdir(SUB)
    import parametric as PR
    rows = PR.assemble()[0]; os.chdir(cwd)
    ids = np.array([r["image_id"] for r in rows])
    img = pd.DataFrame(dict(d=dom, i=ids)).groupby("d").i.rank(method="dense").astype(int).values - 1
    chosen = {r: np.empty(len(Pb), int) for r in RULES}
    fixed_i = np.empty(len(Pb), int)
    for dn in domains:
        tr, mu, sd, Rs = fold(Zb, ci, dom, dn)
        lab = ci[tr]; Pref = Pb[tr]
        cond_best = np.array([Pref[lab == l].mean(0).argmax() for l in range(len(conds))])
        fixed = int(Pref.mean(0).argmax())
        q = np.where(~tr)[0]
        Q = (Zb[q] - mu) / sd
        d2 = (Q ** 2).sum(1)[:, None] - 2 * Q @ Rs.T + (Rs ** 2).sum(1)[None]
        d2[ci[q][:, None] == lab[None, :]] = np.inf                  # remove the query's own condition
        fixed_i[q] = fixed
        for r in RULES:
            chosen[r][q] = choose(r, d2, Pref, lab, cond_best, fixed)
        log(f"fold {dn}")
    di = np.array([domains.index(x) for x in dom])
    res = []
    G = np.full((10, 30, len(conds), len(RULES) * 2), np.nan)
    for j, r in enumerate(RULES):
        p = Pb[ar, chosen[r]]
        G[di, img, ci, j] = p - Pb[ar, fixed_i]
        G[di, img, ci, len(RULES) + j] = p - Pb[ar, chosen["nn1"]]
        res.append(dict(rule=r, mean_psnr=p.mean(), share_fixed=(chosen[r] == fixed_i).mean()))
    assert np.isfinite(G).all()
    pt, lo, hi = boot_gain(G)
    df = pd.DataFrame(res)
    df["gain_vs_fixed"] = pt[:len(RULES)]; df["vs_nn1"] = pt[len(RULES):]
    df["vs_nn1_lo"] = lo[len(RULES):]; df["vs_nn1_hi"] = hi[len(RULES):]
    df["oracle_gain"] = (Pb.max(1) - Pb[ar, fixed_i]).mean()
    best = df.sort_values(["mean_psnr"], ascending=False, kind="stable").iloc[0]
    # simplicity tie-break: nn1, then smaller k, already the RULES order; stable sort keeps it
    df.to_csv(HERE / "results" / "prudent_bank_validation.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))
    choice = dict(rule=str(best.rule), chosen_on="bank only, leave-one-domain-and-condition-out",
                  written=time.strftime("%Y-%m-%d %H:%M:%S"), bank_mean_psnr=float(best.mean_psnr),
                  bank_vs_nn1=float(best.vs_nn1))
    CHOICE.write_text(json.dumps(choice, indent=2))
    log(f"chosen: {choice['rule']} -> {CHOICE}")


def apply():
    if not CHOICE.exists():
        raise SystemExit("no frozen choice: run `select` first (bank only)")
    rule = json.loads(CHOICE.read_text())["rule"]
    names = MD.UNION36
    sc = np.load(HERE / "results" / "mixtures_scores36.npz", allow_pickle=True)
    ds = np.load(HERE / "results" / "desc_d13.npz", allow_pickle=True)
    rows = MD.load_manifest(); keys = [r["row_key"] for r in rows]
    assert [str(k) for k in sc["row_keys"]] == keys == [str(k) for k in ds["row_keys"]]
    P = sc["P"]; Zm = ds["Z"]
    m = pd.DataFrame(rows)
    Pb, Zb, cond, dom = load_bank(names)
    conds = sorted(set(cond)); ci = np.array([conds.index(c) for c in cond])
    arms = ["nn1", rule] if rule != "nn1" else ["nn1"]
    ch = {r: np.empty(len(P), int) for r in arms}; fixed_i = np.empty(len(P), int)
    for dn in sorted(set(dom)):
        tr, mu, sd, Rs = fold(Zb, ci, dom, dn)
        lab = ci[tr]; Pref = Pb[tr]
        cond_best = np.array([Pref[lab == l].mean(0).argmax() for l in range(len(conds))])
        fixed = int(Pref.mean(0).argmax())
        q = np.where(m.domain_name.values == dn)[0]
        Q = (Zm[q] - mu) / sd
        d2 = (Q ** 2).sum(1)[:, None] - 2 * Q @ Rs.T + (Rs ** 2).sum(1)[None]
        fixed_i[q] = fixed
        for r in arms:
            ch[r][q] = choose(r, d2, Pref, lab, cond_best, fixed)
    ar = np.arange(len(P))
    df = m[["pair", "fam_a", "fam_b", "domain", "domain_name", "image_id"]].copy()
    df["fixed"] = P[ar, fixed_i]; df["oracle"] = P.max(1)
    for r in arms:
        df[r] = P[ar, ch[r]]; df[r + "_name"] = [names[i] for i in ch[r]]
    df["stratum"] = [stratum(a, b) for a, b in zip(df.fam_a, df.fam_b)]
    df["img"] = df.groupby("domain_name").image_id.rank(method="dense").astype(int) - 1
    pairs = [f"{a}+{b}" for a, b in MD.PAIRS]; df["pi"] = df.pair.map({p: i for i, p in enumerate(pairs)})
    df.to_csv(HERE / "results" / "prudent_mixtures_cells.csv", index=False)
    subsets = {"all 45": df.index == df.index}
    subsets.update({f"stratum {s}": (df.stratum == s).values for s in STRATA})
    subsets["sensor/ISP 8 (post hoc)"] = df.pair.isin(SENSOR8).values
    out = []
    for s, msk in subsets.items():
        x = df[msk]; pp = sorted(set(x.pi)); loc = {p: i for i, p in enumerate(pp)}
        cols = [x[r] - x.fixed for r in arms] + ([x[rule] - x.nn1] if rule != "nn1" else []) + [x.oracle - x.fixed]
        G = np.full((10, 30, len(pp), len(cols)), np.nan)
        G[x.domain.values, x.img.values, x.pi.map(loc).values] = np.stack(cols, 1)
        pt, lo, hi = boot_gain(G)
        labs = [f"{r} - fixed" for r in arms] + ([f"{rule} - nn1"] if rule != "nn1" else []) + ["oracle - fixed"]
        out.append(dict(subset=s, **{l: f"{p:+.2f} [{a:+.2f}, {b:+.2f}]" for l, p, a, b in zip(labs, pt, lo, hi)},
                        share_fixed=(x[rule + "_name"] == "S_SCUNet_real").mean() if rule != "nn1" else np.nan))
    o = pd.DataFrame(out); o.to_csv(HERE / "results" / "prudent_mixtures_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(f"rule: {rule}"); print(o.to_string(index=False))
    per = df.assign(nn1_g=df.nn1 - df.fixed, rule_g=df[rule] - df.fixed).groupby("pair")[["nn1_g", "rule_g"]].mean()
    print(per.loc[SENSOR8].round(2).to_string())
    print("largest changes:"); per["d"] = per.rule_g - per.nn1_g
    print(per.sort_values("d").iloc[list(range(4)) + list(range(-4, 0))].round(2).to_string())


if __name__ == "__main__":
    {"select": select, "apply": apply}[sys.argv[1]]()
