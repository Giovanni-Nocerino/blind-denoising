"""Z17 - the 17-coordinate superset from which every descriptor variant is a column subset.

Computing the superset once means the ablation costs nothing: X13, Z13 and the reduced variants are
slices of the same tensor, evaluated on the same regenerated images with the same noise seeds, so
differences between them cannot come from anything but the coordinates themselves.

    0-4    marg_var, marg_skew, marg_kurt, sig_slope, spat_rlag01     shared by every variant
    5-12   freq_band0..7        fractional radial band energies       frequency-DEPENDENT
    13-16  peak_prom, line_frac, ang_conc, anisotropy                 frequency-INVARIANT

Coordinates 0-12 reproduce the published X13 exactly (see bench.check_bridge).
"""
from __future__ import annotations
import numpy as np
from .z13 import four_phase, _channels, _marginal, _sig_vbins, _sig_slope, _autocorr01, \
                  _radial_bands, structural

NAMES = ["marg_var", "marg_skew", "marg_kurt", "sig_slope", "spat_rlag01"] \
      + [f"freq_band{i}" for i in range(8)] \
      + ["peak_prom", "line_frac", "ang_conc", "anisotropy"]

M = [0, 1, 2, 3, 4]                       # marginal + signal + spatial
B = [5, 6, 7, 8, 9, 10, 11, 12]           # the eight radial bands
S = [13, 14, 15, 16]                      # the four structural functionals

#: The paper has one descriptor: Z13. It was motivated a priori, on physics, and that motivation
#: is the argument - not a leaderboard. X13 is gone.
REPRESENTATIONS = {"Z13": M + B[:4] + S}

#: Monotone scale correction, applied BEFORE the per-fold z-score (adopted 17 Sept 2026, after the
#: parametric freeze). marg_var spans about two orders of magnitude and marg_kurt exceeds 100 under
#: impulse noise, so a plain z-score lets a few conditions set the scale of the whole axis.
#: No fitted parameter; monotone; the other coordinates are untouched.
SCALE_CORRECTION = {"marg_var": np.log, "marg_kurt": np.arcsinh}
SCALES = ("none", "log")


def scale_correct(Z, names, scale="log"):
    """Return a copy of Z with the scale correction applied to the named coordinates."""
    if scale not in SCALES:
        raise ValueError(f"unknown scale {scale!r}")
    Z = np.array(Z, dtype=float, copy=True)
    if scale == "none":
        return Z
    names = [str(n) for n in names]
    for n, fn in SCALE_CORRECTION.items():
        if n not in names:
            raise ValueError(f"{n} is not among the coordinates; refusing a partial correction")
        i = names.index(n)
        if n == "marg_var" and (Z[..., i] <= 0).any():
            raise ValueError("non-positive marg_var; the log is undefined")
        Z[..., i] = fn(Z[..., i])
    return Z


#: Block ablation, computed only with --ablation. Available for inspecting the choice of
#: thirteen coordinates; never reported by default.
ABLATION = {
    "Z13": M + B[:4] + S,
    "Z13 without bands": M + S,
    "Z13 without structural": M + B[:4],
    "bands only": B[:4],
    "structural only": S,
}

def z17(img) -> np.ndarray:
    """Full 17-D superset for one image. Accepts (H,W) or (H,W,3) in [0,255]."""
    r_flat, m_flat, planes = [], [], []
    for ch in _channels(img):
        rs, ms = four_phase(ch)
        for r, m in zip(rs, ms):
            r_flat.append(r.ravel()); m_flat.append(m.ravel()); planes.append(r)
    r_all = np.concatenate(r_flat); m_all = np.concatenate(m_flat)
    var, skew, kurt = _marginal(r_all)
    slope = _sig_slope(_sig_vbins(r_all, m_all))
    lag01 = float(np.mean([_autocorr01(p) for p in planes]))
    bands = np.mean([_radial_bands(p) for p in planes], axis=0)          # all eight
    lum = np.asarray(img, float); lum = lum if lum.ndim == 2 else lum.mean(-1)
    v = np.concatenate([[var, skew, kurt, slope, lag01], bands, structural(lum)])
    return np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
