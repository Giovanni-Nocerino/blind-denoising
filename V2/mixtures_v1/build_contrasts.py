#!/usr/bin/env python3
"""dsdec rewritten with decorrelated spatial axes (`dscon`). POST-FREEZE, post hoc (30 Nov 2026).

    python build_contrasts.py

dsdec holds four spatial statistics that move together across conditions (r 0.83-0.96): row_exc,
tilt_d2, tilt_r3, tilt_c3. Their common factor is HOW MUCH spatially correlated noise there is; what
separates the families is the pattern among them. They are replaced by four contrasts of the same Haar
band variances (every term is a log ratio to the level-1 diagonal band, stats_lib.py), fixed before
any evaluation:

  corr_amount = mean(tilt_d2, tilt_d3, tilt_r3, tilt_c3)      how much excess at coarse scales
  corr_scale  = tilt_d3 - tilt_d2                              >0 low-pass (correlated), <0 band-pass
                                                               at scale 2 (annular)
  corr_orient = ((row_exc - col_exc) + (tilt_r3 - tilt_c3)) / 2 signed orientation, fine and coarse
  fine_hv     = (row_exc + col_exc) / 2                        excess of the horizontal and vertical
                                                               detail over the diagonal at level 1

The other three coordinates of dsdec are kept: d13_marg_var, imp_frac, clip_frac (7 in total).
"""
from __future__ import annotations
import os, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent; SUB = EXP.parent / "submission"
sys.path[:0] = [str(HERE), str(SUB / "lib"), str(EXP / "descriptor")]
import mixture_design as MD                                          # noqa: E402

NAMES = ["corr_amount", "corr_scale", "corr_orient", "fine_hv", "d13_marg_var", "imp_frac", "clip_frac"]


def contrasts(T, z13, lib_names, n13):
    g = lambda n: T[:, lib_names.index(n)]
    amount = (g("tilt_d2") + g("tilt_d3") + g("tilt_r3") + g("tilt_c3")) / 4
    scale = g("tilt_d3") - g("tilt_d2")
    orient = ((g("row_exc") - g("col_exc")) + (g("tilt_r3") - g("tilt_c3"))) / 2
    fine = (g("row_exc") + g("col_exc")) / 2
    return np.stack([amount, scale, orient, fine, z13[:, n13.index("marg_var")], g("imp_frac"), g("clip_frac")], 1)


def main():
    import stats_lib as SL
    from d13_final import NAMES13
    R = HERE / "results"
    lb, lm = np.load(R / "lib_bank.npz"), np.load(R / "lib_mix.npz")
    cwd = os.getcwd(); os.chdir(SUB)
    import parametric as PR
    rows, _, Z13, _, _ = PR.assemble(); os.chdir(cwd)
    Zb = contrasts(lb["T"], np.asarray(Z13, float), SL.NAMES, list(NAMES13))
    Zm = contrasts(lm["T"], np.load(R / "desc_d13.npz")["Z"], SL.NAMES, list(NAMES13))
    assert np.isfinite(Zb).all() and np.isfinite(Zm).all()
    np.savez(R / "bank_dscon.npz", keys=lb["keys"], Z=Zb, names=np.array(NAMES))
    np.savez(R / "desc_dscon.npz", row_keys=np.array([r["row_key"] for r in MD.load_manifest()]), Z=Zm,
             manifest_sha256=MD.MANIFEST_SHA.read_text().strip(), names=np.array(NAMES))
    print("wrote dscon:", NAMES)


if __name__ == "__main__":
    main()
