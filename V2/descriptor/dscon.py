#!/usr/bin/env python3
"""dscon: the descriptor of the journal version. FROZEN 30 November 2026 (Giovanni's decision).

    descriptor(img) -> np.ndarray of 7 values; NAMES lists them.

img: H x W x 3 float array on [0, 255]. CPU, deterministic, no training.

  corr_amount   mean excess of the coarse Haar bands over the level-1 diagonal band
                (tilt_d2, tilt_d3, tilt_r3, tilt_c3): how much spatially correlated noise
  corr_scale    tilt_d3 - tilt_d2: > 0 low-pass correlation, < 0 band-pass at scale 2 (annular)
  corr_orient   ((row_exc - col_exc) + (tilt_r3 - tilt_c3)) / 2: signed orientation, fine and coarse
  fine_hv       (row_exc + col_exc) / 2: excess of horizontal and vertical detail over diagonal, level 1
  marg_var      D13's noise-level coordinate
  imp_frac      log10 fraction of impulse pixels (outlier against the 3x3 median, at 0/255, >= 2 channels)
  clip_frac     log10 fraction of pixels at 0 or 255

Every statistic but marg_var is an excess over what white noise of the same level gives, so white noise
of any level reads ~0. Definitions of the underlying band statistics: stats_lib.py (same folder).
"""
from __future__ import annotations
import numpy as np

NAMES = ["corr_amount", "corr_scale", "corr_orient", "fine_hv", "marg_var", "imp_frac", "clip_frac"]


def from_parts(lib: dict, marg_var: float) -> np.ndarray:
    """The 7 values from the stats_lib dictionary and D13's marg_var (shared by every script)."""
    amount = (lib["tilt_d2"] + lib["tilt_d3"] + lib["tilt_r3"] + lib["tilt_c3"]) / 4
    scale = lib["tilt_d3"] - lib["tilt_d2"]
    orient = ((lib["row_exc"] - lib["col_exc"]) + (lib["tilt_r3"] - lib["tilt_c3"])) / 2
    fine = (lib["row_exc"] + lib["col_exc"]) / 2
    return np.array([amount, scale, orient, fine, marg_var, lib["imp_frac"], lib["clip_frac"]], float)


def descriptor(img) -> np.ndarray:
    import stats_lib as SL, d13_final as Dz
    from d13_final import NAMES13
    z = Dz.z13(np.asarray(img, float))
    return from_parts(SL.stats(img), float(z[list(NAMES13).index("marg_var")]))
