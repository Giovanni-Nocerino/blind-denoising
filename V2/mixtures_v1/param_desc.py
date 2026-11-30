#!/usr/bin/env python3
"""The parametric benchmark (S1, S2, S3, E3), pool of 36, with each descriptor variant. POST-FREEZE.

    python param_desc.py d13 d13fix d13tilt d13v2 ...

Exactly the paper's protocol (parametric.run_split, level ordering, no identity halves, joint
bootstrap over domains and photograph positions, 5000, seed 20260915), with only the descriptor
tensor swapped for results/bank_<name>.npz (same row order, keys checked). Gate: with d13 the gains
must equal the frozen merged-pool run (scratch param36.csv, Union 36: S1 2.3797, S2 1.9475, S3 1.1196, E3 0.8461).
Paired differences against the first descriptor come from the same bootstrap grid.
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

FROZEN = {"S1": 2.379667, "S2": 1.947486, "S3": 1.119575, "E3": 0.846137}


def main(descs):
    os.chdir(SUB)
    import parametric as PR, stats as S, merged_pool as MP
    rows, P, Z13, meta, union = PR.assemble()
    meta, _ = PR.apply_level_ordering(meta)
    photo, n_photo = PR.photo_positions(rows, meta)
    z = np.load("../Experiments/specialists_v2/results/tensors/parametric_specialists_v2.npz", allow_pickle=True)
    kv = {str(k): i for i, k in enumerate(z["keys"])}
    keys = [f"{r['condition_id']}|{r['domain_name']}|{r['image_id']}" for r in rows]
    Pall = np.concatenate([P, np.asarray(z["P"], float)[np.array([kv[k] for k in keys])]], 1)
    names = [MP.ALIASES.get(str(n), str(n)) for n in union] + [str(n) for n in z["names"]]
    u36 = [names.index(n) for n in MD.UNION36]
    tbx = {"Union 36": u36}
    Zs = {}
    for d in descs:
        if d == "d13":
            Zs[d] = np.asarray(Z13, float)
        else:
            b = np.load(HERE / "results" / f"bank_{d}.npz", allow_pickle=True)
            assert [str(k) for k in b["keys"]] == keys
            Zs[d] = np.asarray(b["Z"], float)
    records = {}
    for d in descs:
        for s in PR.G.SPLIT_ORDER:
            per, _ = PR.run_split(Pall, Zs[d], meta, s, tbx, False, photo=photo)
            records[(d, s)] = per["Union 36"]
    draws = PR.bootstrap_joint({f"{d}|{s}": records[(d, s)] for (d, s) in records}, n_photo)
    ci = lambda x: (np.percentile(x, 2.5), np.percentile(x, 97.5))
    out = []
    for d in descs:
        for s in PR.G.SPLIT_ORDER + ["E3"]:
            if s == "E3":
                g = lambda dd: draws[f"{dd}|S1"]["gain_micro"] - 0.5 * (draws[f"{dd}|S2"]["gain_micro"] + draws[f"{dd}|S3"]["gain_micro"])
                pt = lambda dd: np.concatenate(records[(dd, "S1")])[:, 1].mean() - 0.5 * (
                    np.concatenate(records[(dd, "S2")])[:, 1].mean() + np.concatenate(records[(dd, "S3")])[:, 1].mean())
                gd, p, p0, g0 = g(d), pt(d), pt(descs[0]), g(descs[0])
                head = np.nan
            else:
                A = np.concatenate(records[(d, s)]); A0 = np.concatenate(records[(descs[0], s)])
                gd, g0 = draws[f"{d}|{s}"]["gain_micro"], draws[f"{descs[0]}|{s}"]["gain_micro"]
                p, p0, head = A[:, 1].mean(), A0[:, 1].mean(), A[:, 2].mean()
            lo, hi = ci(gd); dlo, dhi = ci(gd - g0)
            out.append(dict(descriptor=d, split=s, gain=p, lo=lo, hi=hi, headroom=head,
                            vs_first=p - p0, vs_lo=dlo, vs_hi=dhi))
    df = pd.DataFrame(out)
    for s, v in FROZEN.items():
        got = df[(df.descriptor == "d13") & (df.split == s)].gain
        if len(got) and abs(got.item() - v) > 1e-3:
            raise SystemExit(f"gate failed: d13 {s} gain {got.item():.4f} vs frozen {v}")
    print("[gate] d13 reproduces the frozen Union 36 parametric gains" if "d13" in descs else "")
    df.to_csv(HERE / "results" / "param_desc.csv", index=False)
    df["gain [CI]"] = [f"{g:+.2f} [{l:+.2f}, {h:+.2f}]" for g, l, h in zip(df.gain, df.lo, df.hi)]
    df[f"vs {descs[0]} [CI]"] = [f"{g:+.2f} [{l:+.2f}, {h:+.2f}]" for g, l, h in zip(df.vs_first, df.vs_lo, df.vs_hi)]
    pd.set_option("display.width", 200)
    print(df.pivot(index="descriptor", columns="split", values="gain [CI]").reindex(descs).to_string())
    print(df.pivot(index="descriptor", columns="split", values=f"vs {descs[0]} [CI]").reindex(descs).to_string())
    print("headroom (oracle - fixed):", df[df.descriptor == descs[0]].set_index("split").headroom.round(2).to_dict())
    # per family, S1, for the first and the last descriptor
    fams = PR.G.FAMILY_ORDER
    for d in (descs[0], descs[-1]):
        A = np.concatenate(records[(d, "S1")])
        print(d, "S1 per family:", {f: round(A[A[:, 0] == k, 1].mean(), 2) for k, f in enumerate(fams)})


if __name__ == "__main__":
    main(sys.argv[1:])
