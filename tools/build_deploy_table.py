"""Build the deploy-mode routing table: the only artifact the demo router needs at run time.

WHY THIS FILE EXISTS, AND HOW IT DIFFERS FROM THE PAPER
    Every number in the paper comes from leave-one-domain-out folds: the standardisation, the
    condition -> candidate table and the fixed baseline are fitted on nine content domains and the
    tenth is held out, so that no query is ever routed with knowledge of its own content domain.
    That is the right protocol for MEASURING the method and the wrong one for USING it: a deployed
    router has no held-out domain to respect, and withholding nine tenths of its own calibration
    evidence would only make it worse.

    So this table is fitted on all ten domains and all fourteen calibration conditions at once.
    It is a deployment convenience, not a published result, and no figure or table in the paper is
    computed from it. The protocol numbers stay where they are, in lib/loaders.fold().

WHAT IS IN THE TABLE
    mu, sd              (13,)       z-score fitted on the 10 x 14 x 30 calibration cells
    refs                (4200, 13)  those cells, standardised: the 1-NN reference set
    ref_cond            (4200,)     index into lib_conditions for each reference cell
    lib_conditions      (14,)       the calibration conditions, in the frozen order
    coord_names         (13,)       D13 coordinate names, in the frozen order
    best__<pool>        (14,)       index into names__<pool>: the candidate with the highest mean
                                    PSNR on that condition, averaged over domains and photographs
    perf__<pool>        (14, K)     that mean PSNR, kept so the router can report a margin
    fixed__<pool>       scalar      the single best candidate overall: the no-routing baseline
    names__<pool>       (K,)        candidate names, in the frozen column order

    python tools/build_deploy_table.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "lib"))

import loaders as L                                                            # noqa: E402

OUT = os.path.join(ROOT, "deploy", "routing_table.npz")
SCALE = "log"


def build(scale: str = SCALE) -> dict:
    D = L.load_discrete(scale=scale)
    Z, lib = D["Z"], D["lib"]
    n_dom, n_img = Z.shape[0], Z.shape[2]

    A = Z[:, lib]                                                  # (10, 14, 30, 13)
    flat = A.reshape(-1, A.shape[-1])
    mu, sd = flat.mean(0), flat.std(0)
    sd = np.where(sd == 0, 1.0, sd)
    refs = ((A - mu) / sd).reshape(-1, A.shape[-1])
    ref_cond = np.tile(np.repeat(np.arange(len(lib)), n_img), n_dom)
    if len(ref_cond) != len(refs):
        raise RuntimeError("the reference labels and the reference block disagree")

    out = dict(mu=mu, sd=sd, refs=refs, ref_cond=ref_cond,
               lib_conditions=np.array([str(D["conds"][i]) for i in lib]),
               coord_names=np.array([str(n) for n in D["coord_names"]]),
               scale=np.array(scale), n_domains=np.array(n_dom), n_images=np.array(n_img),
               specialists=np.array(D["specialists"]))

    for pool in D["toolboxes"]:
        P, names = D["P"][pool]
        perf = P[:, lib].mean(axis=(0, 2))                         # (14, K)
        out[f"perf__{pool}"] = perf
        out[f"best__{pool}"] = perf.argmax(1)
        out[f"fixed__{pool}"] = np.array(int(P[:, lib].mean(axis=(0, 1, 2)).argmax()))
        out[f"names__{pool}"] = np.array([str(n) for n in names])
    return out


def verify(t: dict, min_identical: int = 12) -> None:
    """The deploy table must agree with the published per-fold tables.

    The two are fitted differently on purpose - all ten domains here, nine there - so they are not
    required to be equal. They are required to be nearly equal: a condition whose best candidate
    moves when one content domain joins the fit was never a decided condition, whereas a wholesale
    disagreement would mean the table is indexed wrongly, which is the one error that would be
    silent at run time. Checking it here costs a second and makes the artifact self-proving.
    """
    D = L.load_discrete(scale=str(t["scale"]))
    n_cond = len(t["lib_conditions"])
    for pool in D["toolboxes"]:
        folds = np.array([L.fold(D, pool, td)["best_for_lib"] for td in range(D["Z"].shape[0])])
        same = [int((folds[:, c] == t[f"best__{pool}"][c]).all()) for c in range(n_cond)]
        if sum(same) < min_identical:
            raise RuntimeError(f"{pool}: the deploy table matches the per-fold tables on only "
                               f"{sum(same)}/{n_cond} conditions; it is probably mis-indexed")
        print(f"  {pool:<16} agrees with all ten folds on {sum(same)}/{n_cond} conditions")


def main():
    t = build()
    verify(t)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(OUT, **t)
    print(f"wrote {os.path.relpath(OUT, ROOT)}  "
          f"{len(t['refs'])} reference cells, {len(t['lib_conditions'])} conditions")
    for pool in [k[len("names__"):] for k in t if k.startswith("names__")]:
        names, best = t[f"names__{pool}"], t[f"best__{pool}"]
        chosen = sorted({str(names[b]) for b in best})
        print(f"  {pool:<16} {len(names):>2} candidates, "
              f"{len(chosen)} ever chosen: {', '.join(chosen)}")
        print(f"{'':<18} no-routing baseline: {names[int(t[f'fixed__{pool}'])]}")


if __name__ == "__main__":
    main()
