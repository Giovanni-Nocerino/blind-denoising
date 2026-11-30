"""Frozen parametric PSNR for the scorer's reproduction gate. Used only by `mixture_design freeze`,
locally, where the bundle and the specialists' parametric tensor are on disk.

The gate cells are parametric cells (photographs 31-60), never mixture cells: they already have a
frozen PSNR for all 36 candidates, computed on the cluster by b2v3_generate (23 candidates) and by
specialists_v2 (14 specialists). The scorer must reproduce them before it scores anything.
"""
from __future__ import annotations
import os, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SUB = Path(os.environ.get("BUNDLE_ROOT", HERE.parent.parent / "submission")).resolve()
SPEC_PARAM = HERE.parent / "specialists_v2" / "results" / "tensors" / "parametric_specialists_v2.npz"
ALIAS = {"S_SwinIR_s15": "S_SwinIR"}
GATE_DOMAIN_OFFSET = 3          # family k is taken from domain (k + 3) % 10, test half, first file


def _parametric():
    cwd = os.getcwd()
    for p in ("lib", "tools"):
        if str(SUB / p) not in sys.path:
            sys.path.insert(0, str(SUB / p))
    os.chdir(SUB)
    try:
        import parametric as PR
        rows, P, _, _, union = PR.assemble()
    finally:
        os.chdir(cwd)
    names = [ALIAS.get(str(u), str(u)) for u in union]
    z = np.load(SPEC_PARAM, allow_pickle=True)
    kv = {str(k): i for i, k in enumerate(z["keys"])}
    keys = [f"{r['condition_id']}|{r['domain_name']}|{r['image_id']}" for r in rows]
    Ps = np.asarray(z["P"], float)[[kv[k] for k in keys]]
    return keys, np.concatenate([P, Ps], 1), names + [str(n) for n in z["names"]]


def gate_cells(manifest_rows, comps, union36, level):
    keys, P, names = _parametric()
    col = [names.index(n) for n in union36]
    at = {k: i for i, k in enumerate(keys)}
    domains = sorted({r["domain_name"] for r in manifest_rows})
    out = []
    for k, fam in enumerate(comps):
        dom = domains[(k + GATE_DOMAIN_OFFSET) % len(domains)]
        cand = sorted((r for r in manifest_rows if r["family"] == fam and int(r["level"]) == level
                       and r["domain_name"] == dom and r["image_half"] == "test"),
                      key=lambda r: r["image_id"])
        r = cand[0]
        rk = f"{r['condition_id']}|{r['domain_name']}|{r['image_id']}"
        exp = P[at[rk], col]
        out.append(dict(row={c: (r[c] if isinstance(r[c], (int, float, bool)) else str(r[c]))
                             for c in ("family", "shift_axis", "param_value", "nuisance_json",
                                       "parameters_json", "generator_condition_key",
                                       "condition_id", "domain_name", "image_id",
                                       "noise_seed")},
                        expected={n: float(v) for n, v in zip(union36, exp)}))
    return out, None
