#!/usr/bin/env python3
"""A strong-JPEG row for the routing example over all 36 candidates (POST-FREEZE, 14 November 2026).

    FBCNN_REPO=<FBCNN clone> python fig_example_jpeg.py [--device cpu]

Companion of tools/build_fig_routing_example.py, same layout. The cell is a strong
clean-JPEG image (strong_jpeg.py, quality 5 or 10) routed with the "all covered" protocol of
score_route.py over the 37 candidates of the merged pool plus FBCNN, JPEG references in the bank:
the setting of Appendix O (+0.52 dB over SCUNet on q20/10/5). Candidate images are those routed
to FBCNN whose gain over SCUNet is closest to the median of that quality, so they are typical.

Gates: the rebuilt cell gives the frozen gauss_s1.2 PSNR to 1e-9; SCUNet reproduces its frozen PSNR
within 0.10 dB and FBCNN within 0.05 dB (the frozen values come from CUDA); the routing reproduces
the published mean (27.4996 dB) and picks FBCNN against best overall SCUNet in every chosen cell.

Writes strong/fig_example/ (one row per cell, and the three-row figure impulse / Gaussian + impulse / JPEG).
"""
from __future__ import annotations
import argparse, os, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
os.environ.setdefault("JPEG_VARIANT", "fbcnn")
import strong_jpeg as SJ                                   # noqa: E402
SJ._patch()
SR = SJ.SR; JCL, J, L = SR.JCL, SR.J, SR.L
import merged_pool as MP, merged_pool_new_conditions as MPN, d13_final   # noqa: E402
import build_fig_routing_example as FX                    # noqa: E402

OUT = HERE / "strong" / "fig_example"
CELLS = [(5, 2, 1), (5, 0, 1), (5, 4, 6), (5, 8, 25),     # (quality, domain, image)
         (10, 2, 12), (10, 4, 29), (10, 5, 26), (10, 0, 19)]
ROUTED_MEAN = 27.499617360496735
TOL = {"S_SCUNet_real": 0.10, "FBCNN": 0.05}


def routing():
    D = L.load_discrete()
    g = np.load(JCL.OUT, allow_pickle=True); JCL._check(g, D)
    ZJ = d13_final.z13_from_z17(np.asarray(g["Z17"], float), D["scale"]); SR.ZJ = ZJ
    sc = np.load(SR.SCORES, allow_pickle=True)
    mf, mj = np.asarray(sc["P_frozen"], float)[..., None], np.asarray(sc["P_jpeg"], float)[..., None]
    Pn = {p: JCL.pool_tensor(D, p, g) for p in JCL.POOLS}
    Pu, un = MP.build_union(D); Pn["union_36"] = MPN.union_new(D, Pn, un)
    names = un + [SR.JNAME]
    D = dict(D, P={**D["P"], "union_37": (np.concatenate([Pu, mf], -1), names)})
    PJ = np.concatenate([Pn["union_36"], mj], -1)
    n = SR.route_jpeg(D, "union_37", PJ, ZJ, "all covered")
    if abs(n["routed"].mean() - ROUTED_MEAN) > 1e-9:
        raise RuntimeError(f"routing gives {n['routed'].mean():.6f}, published {ROUTED_MEAN}")
    return D, g, PJ, names, n


def main(a):
    import torch
    import general_new_conditions as GN, specialists_new_conditions as SN
    D, g, PJ, names, n = routing()
    dev = torch.device(a.device)
    import deepinv.models as M
    nets = {"S_SCUNet_real": M.SCUNet(pretrained="download").to(dev).eval(), "FBCNN": SR.load_fbcnn(dev)}
    run = {"S_SCUNet_real": lambda y: GN.apply_neural(nets["S_SCUNet_real"], None, 255., y, dev),
           "FBCNN": lambda y: SN.denoise(nets["FBCNN"], y[None], dev, 1)[0]}
    check = J._zoo()[SN.CHECK_CANDIDATE]
    gref = np.asarray(g["P"], float)[..., [str(x) for x in g["names"]].index(SN.CHECK_CANDIDATE)]
    Q = list(SR.Q)
    rows = []
    for q, di, ii in CELLS:
        k = Q.index(q)
        f = L.fold(D, "union_37", di)
        if f["fixed_name"] != "S_SCUNet_real" or names[n["choice"][di, k, ii]] != "FBCNN":
            raise RuntimeError(f"q{q} {di} {ii}: fixed {f['fixed_name']}, routed {names[n['choice'][di, k, ii]]}")
        im = J.load_domain(str(SR.IMAGENETTE), D["domains"][di])[ii]
        y = JCL.corrupt(im, q)
        if abs(J.psnr(im, np.stack([check(y[..., c]) for c in range(3)], -1)) - gref[di, k, ii]) > 1e-9:
            raise RuntimeError(f"input gate failed at q{q} {di} {ii}")
        out = {}
        for nm, fn in run.items():
            o = np.clip(np.asarray(fn(y), float), 0, 255)
            d = abs(J.psnr(im, o) - PJ[di, k, ii, names.index(nm)])
            if d > TOL[nm]:
                raise RuntimeError(f"network gate failed: {nm} at q{q} {di} {ii}, |dPSNR| {d:.4f} dB")
            out[nm] = o
        pf, pr = PJ[di, k, ii, names.index("S_SCUNet_real")], PJ[di, k, ii, names.index("FBCNN")]
        J.log(f"q{q} {D['domains'][di]} {ii}: input {J.psnr(im, y):.2f}  SCUNet {pf:.2f}  FBCNN {pr:.2f}")
        rows.append(dict(q=q, domain=D["domains"][di], ii=ii, clean=im, noisy=y,
                         fixed=out["S_SCUNet_real"], routed=out["FBCNN"], label=f"JPEG, quality {q}",
                         name_fixed="SCUNet", name_routed="FBCNN",
                         p_noisy=J.psnr(im, y), p_fixed=pf, p_routed=pr))
    OUT.mkdir(parents=True, exist_ok=True)
    for R in rows:
        FX.draw([R], str(OUT / f"jpeg{R['q']}_{R['domain']}_{R['ii']}"))
    first36 = {}
    for R in FX.rows_36(argparse.Namespace(imagenette=str(SR.IMAGENETTE))):
        first36.setdefault(R["cond"], R)
    FX.draw([first36["sp_8pct"], first36["G25+SP5_p03"], rows[0]], str(OUT / "fig_routing_example_36_jpeg"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    main(ap.parse_args())
