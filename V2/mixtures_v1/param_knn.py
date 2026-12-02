#!/usr/bin/env python3
"""The parametric benchmark (S1, S2, S3, E3), pool of 36, with k-NN routing. Post-freeze (2 Dec 2026).

    python param_knn.py        # -> results/param_knn.csv

Exactly the protocol of param_desc.py (parametric.run_split: level ordering, no identity halves,
per-fold fixed candidate and condition labels, joint bootstrap over domains and photograph
positions, 5000 draws, seed 20260915), with one change: the router may average over the k nearest
references. Each reference condition maps to its mean PSNR vector over that fold's references; a
query takes the mean of those vectors over its k nearest references and picks the argmax. For k = 1
this is the conference router.

Runs: D13 1-NN (conference), dscon 1-NN, dscon + gamma 1-NN and 5-NN (the TIP descriptor).
Gates: D13 1-NN equals the frozen Union 36 gains (param_desc.FROZEN); dscon 1-NN equals
results/param_desc.csv. gamma is column 0 of fixstats_bank.npz (keys checked against bank_dscon.npz).
"""
from __future__ import annotations
import os, sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SUB = HERE.parent.parent / "submission"
sys.path[:0] = [str(HERE), str(SUB / "lib"), str(SUB / "tools")]
import mixture_design as MD                                          # noqa: E402
from param_desc import FROZEN                                        # noqa: E402

RUNS = [("D13", "d13", 1), ("dscon", "dscon", 1), ("dscon+gamma", "dscon_gamma", 1),
        ("dscon+gamma", "dscon_gamma", 5)]


def knn(Z, ref_i, qry_i, k):
    """Indices into ref_i of the k nearest references (standardised on this fold's references)."""
    R = Z[ref_i]; mu, sd = R.mean(0), R.std(0); sd = np.where(sd < 1e-9, 1.0, sd)
    R = (R - mu) / sd; Q = (Z[qry_i] - mu) / sd; rr = (R ** 2).sum(1)
    out = np.empty((len(Q), k), int)
    for i in range(0, len(Q), 512):
        q = Q[i:i + 512]; d = (q ** 2).sum(1)[:, None] - 2 * q @ R.T + rr[None]
        out[i:i + 512] = d.argmin(1)[:, None] if k == 1 else np.argpartition(d, k - 1, 1)[:, :k]
    return out


def run_split(PR, P, Z, meta, split, idx, k, photo):
    """parametric.run_split for one toolbox, with the k-NN router."""
    role = meta["split"][split]
    fam_index = {f: i for i, f in enumerate(PR.G.FAMILY_ORDER)}
    is_ref, is_qry = role == "calibration", role == "test"
    out = []
    Pc = P[:, idx]
    for t in sorted(set(meta["domain"].tolist())):
        ref_i = np.flatnonzero(is_ref & (meta["domain"] != t))
        qry_i = np.flatnonzero(is_qry & (meta["domain"] == t))
        ref_cond = meta["condition"][ref_i]
        conds = sorted(set(ref_cond.tolist())); ci = {c: j for j, c in enumerate(conds)}
        Lmean = np.stack([Pc[ref_i[ref_cond == c]].mean(0) for c in conds])
        lab = np.array([ci[c] for c in ref_cond])
        nk = knn(Z, ref_i, qry_i, k)
        routed = Lmean[lab[nk]].mean(1).argmax(1)
        fixed = int(Pc[ref_i].mean(0).argmax())
        block = Pc[qry_i]
        p_fixed, p_routed, p_oracle = block[:, fixed], block[np.arange(len(qry_i)), routed], block.max(1)
        fam = np.array([fam_index[f] for f in meta["family"][qry_i]])
        out.append(np.stack([fam, p_routed - p_fixed, p_oracle - p_fixed, p_fixed, p_routed, p_oracle,
                             np.asarray(photo)[qry_i]], 1))
    return out


def main():
    os.chdir(SUB)
    import parametric as PR, merged_pool as MP
    rows, P, Z13, meta, union = PR.assemble()
    meta, _ = PR.apply_level_ordering(meta)
    photo, n_photo = PR.photo_positions(rows, meta)
    z = np.load("../Experiments/specialists_v2/results/tensors/parametric_specialists_v2.npz", allow_pickle=True)
    kv = {str(k): i for i, k in enumerate(z["keys"])}
    keys = [f"{r['condition_id']}|{r['domain_name']}|{r['image_id']}" for r in rows]
    Pall = np.concatenate([P, np.asarray(z["P"], float)[np.array([kv[k] for k in keys])]], 1)
    names = [MP.ALIASES.get(str(n), str(n)) for n in union] + [str(n) for n in z["names"]]
    u36 = [names.index(n) for n in MD.UNION36]

    b = np.load(HERE / "results" / "bank_dscon.npz", allow_pickle=True)
    f = np.load(HERE / "results" / "fixstats_bank.npz", allow_pickle=True)
    assert [str(x) for x in b["keys"]] == keys == [str(x) for x in f["keys"]]
    assert str(f["names"][0]) == "gamma"
    Zs = {"d13": np.asarray(Z13, float), "dscon": np.asarray(b["Z"], float),
          "dscon_gamma": np.c_[np.asarray(b["Z"], float), np.asarray(f["T"], float)[:, 0]]}

    records = {}
    for lab, d, k in RUNS:
        for s in PR.G.SPLIT_ORDER:
            records[(lab, k, s)] = run_split(PR, Pall, Zs[d], meta, s, u36, k, photo)
    draws = PR.bootstrap_joint({f"{a}|{k}|{s}": v for (a, k, s), v in records.items()}, n_photo)
    ci = lambda x: (np.percentile(x, 2.5), np.percentile(x, 97.5))
    out = []
    for lab, d, k in RUNS:
        for s in PR.G.SPLIT_ORDER + ["E3"]:
            if s == "E3":
                gd = draws[f"{lab}|{k}|S1"]["gain_micro"] - 0.5 * (draws[f"{lab}|{k}|S2"]["gain_micro"] + draws[f"{lab}|{k}|S3"]["gain_micro"])
                m = {x: np.concatenate(records[(lab, k, x)])[:, 1].mean() for x in PR.G.SPLIT_ORDER}
                p, head = m["S1"] - 0.5 * (m["S2"] + m["S3"]), np.nan
            else:
                A = np.concatenate(records[(lab, k, s)]); gd = draws[f"{lab}|{k}|{s}"]["gain_micro"]
                p, head = A[:, 1].mean(), A[:, 2].mean()
            lo, hi = ci(gd)
            out.append(dict(descriptor=lab, k=k, split=s, gain=p, lo=lo, hi=hi, oracle=head,
                            n=sum(len(x) for x in records[(lab, k, "S1" if s == "E3" else s)])))
    df = pd.DataFrame(out)
    pdsc = pd.read_csv(HERE / "results" / "param_desc.csv")
    for s, v in FROZEN.items():
        got = df[(df.descriptor == "D13") & (df.k == 1) & (df.split == s)].gain.item()
        assert abs(got - v) < 1e-3, f"gate: D13 {s} {got:.4f} vs frozen {v}"
        want = pdsc[(pdsc.descriptor == "dscon") & (pdsc.split == s)].gain.item()
        got = df[(df.descriptor == "dscon") & (df.k == 1) & (df.split == s)].gain.item()
        assert abs(got - want) < 1e-6, f"gate: dscon {s} {got:.4f} vs param_desc {want:.4f}"
    print("[gate] D13 1-NN = frozen Union 36; dscon 1-NN = param_desc.csv")
    df.to_csv(HERE / "results" / "param_knn.csv", index=False)
    df["txt"] = [f"{g:+.2f} [{l:+.2f}, {h:+.2f}]" for g, l, h in zip(df.gain, df.lo, df.hi)]
    pd.set_option("display.width", 200)
    print(df.pivot_table(index=["descriptor", "k"], columns="split", values="txt", aggfunc="first").to_string())
    print("oracle:", df[(df.descriptor == "D13")].set_index("split").oracle.round(2).to_dict())


if __name__ == "__main__":
    main()
