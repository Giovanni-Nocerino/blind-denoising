"""Does the router improve when the calibration library grows, as Liu's CNN did with more data?

The symmetric answer to "you gave the CNN nine times the images". The CNN fits weights from 19,440
labelled examples; the router fits nothing, it retrieves against references. So the matching
experiment is not more compute, it is more REFERENCES: the 14 calibration conditions rendered on
photographs at sorted positions 90-329, disjoint from the discrete suite (0-29), the parametric
suite (30-59) and the fresh-photograph test (60-89), and corrupted with seeds disjoint from
everything in the frozen suite.

What moves and what does not:
    references    n in {30, 60, 120, 270} photographs per condition per training domain;
                  standardisation refitted on whatever references the arm uses
    queries       unchanged, the 26 held-out conditions of the held-out domain
    PSNR          unchanged, the frozen tensor
    labels        unchanged, the condition -> best-candidate table estimated from the original cells
so the arms are paired cell by cell and the only moving part is how much evidence the retrieval
step has about what each calibration condition looks like.

This doubles as the second-realization evidence: the extra references carry noise seeds that appear
nowhere else, so an arm that uses them is a partial rerun of the calibration side under new noise.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import loaders as L
import stats as S
from d13_final import z13_from_z17

SIZES = (30, 60, 120, 270)
BASE = 30


def references(D, extra, td, n):
    """Standardised reference bank of n photographs per (condition, training domain)."""
    Z, lib = D["Z"], D["lib"]
    tr = np.array([d for d in range(Z.shape[0]) if d != td])
    base = Z[tr][:, lib]                                            # (9, 14, 30, 13)
    blocks = [base.transpose(1, 0, 2, 3).reshape(len(lib), -1, base.shape[-1])]
    if n > base.shape[2]:
        take = n - base.shape[2]
        ex = np.stack([z13_from_z17(extra[d][:, :take], D["scale"]) for d in tr])
        blocks.append(ex.transpose(1, 0, 2, 3).reshape(len(lib), -1, ex.shape[-1]))
    R = np.concatenate(blocks, axis=1)                              # (14, n*9, 13)
    flat = R.reshape(-1, R.shape[-1])
    mu, sd = flat.mean(0), flat.std(0)
    sd = np.where(sd == 0, 1.0, sd)
    return ((R - mu) / sd).reshape(-1, R.shape[-1]), np.repeat(np.arange(len(lib)), R.shape[1]), mu, sd


def table(D, n_boot=2000):
    """Gain over calibration-fixed at each library size, paired against the frozen n = 30."""
    extra = {i: v["Z17"] for i, v in L.load_library_refs(D["domains"]).items()}
    nd, ni, nc = D["Z"].shape[0], D["Z"].shape[2], len(D["novel"])
    rows = []
    for tb in D["toolboxes"]:
        base_draws = None
        for n in SIZES:
            vals = np.empty((nd, ni, nc, 3))
            hit = []
            for td in range(nd):
                f = L.fold(D, tb, td)
                refs, ref_cond, mu, sd = references(D, extra, td, n)
                Q = (D["Z"][td, D["novel"]].reshape(-1, D["Z"].shape[-1]) - mu) / sd
                d2 = ((Q[:, None] - refs[None]) ** 2).sum(-1)
                sel = f["best_for_lib"][ref_cond[d2.argmin(1)]].reshape(nc, ni)
                Pq = f["Pq"].reshape(nc, ni, -1)
                routed = np.take_along_axis(Pq, sel[..., None], -1)[..., 0]
                oracle = Pq.max(-1)
                vals[td] = np.stack([Pq[..., f["fixed"]], routed, oracle], -1).transpose(1, 0, 2)
                hit.append((routed >= oracle - 1e-9).mean())
            point, draws = S.boot(vals - vals[..., :1], n_boot=n_boot)
            lo, hi = S.ci(draws[:, 1])
            row = dict(pool=tb, pool_label=L.POOL_LABEL[tb], refs_per_condition=n,
                       photographs_per_condition_total=n * (nd - 1),
                       gain=float(point[1]), lo=lo, hi=hi, headroom=float(point[2]),
                       exact_oracle=float(np.mean(hit)))
            if base_draws is None:
                base_draws, base_point = draws[:, 1], float(point[1])
            else:
                d = draws[:, 1] - base_draws
                dlo, dhi = S.ci(d)
                row.update(vs_base=float(point[1] - base_point), vs_base_lo=dlo, vs_base_hi=dhi,
                           vs_base_significant=not (dlo <= 0 <= dhi))
            rows.append(row)
    return pd.DataFrame(rows)
