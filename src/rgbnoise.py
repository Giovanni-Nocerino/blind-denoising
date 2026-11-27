"""RGB noise generation, with the per-channel convention recovered empirically.

Which noises share one 2-D realisation across the three channels was determined by
running each trained specialist on both conventions and keeping the one it handles
best -- i.e. the one it was trained on. Margins were 10-12 dB, not marginal:

  sp_5pct   shared 33.38  vs per-channel 22.72
  banding   shared 36.85  vs per-channel 24.44
  corr_gauss/aniso_h/annular_mid: per-channel wins by 3-4 dB

Physically consistent: impulse and banding are spatial patterns that hit the whole
pixel; correlated fields are per-channel sensor noise that happens to be smooth.
"""
import numpy as np
import fpcore as F

SHARED = ("sp_", "banding")          # one 2-D realisation, broadcast over channels


def _shared(name):
    return any(name.startswith(p) for p in SHARED)


def _apply_base(im, name, rng):
    """im: (H,W,3). One condition, correct channel convention."""
    fn = F.CONDITIONS[name]
    if not _shared(name):
        return np.stack([fn(im[..., c], rng) for c in range(3)], -1)
    h, w = im.shape[:2]
    flat = np.full((h, w), 128.0)
    nf = fn(flat, rng)
    if name.startswith("sp_"):                       # impulse: replace the pixel
        out = im.copy()
        out[nf <= 0.0] = 0.0
        out[nf >= 255.0] = 255.0
        return out
    return im + (nf - flat)[..., None]               # banding: additive 2-D pattern


# spatial pixel-mask mixtures: the mask is 2-D and shared, per the original code
_PAIRS = {f"{nm}_p{int(p*10):02d}": (a, b, p)
          for (nm, a, b), p in [(x, p) for x in
              [("G25+P30", "gaussian_25", "poisson_30"),
               ("G25+SP5", "gaussian_25", "sp_5pct"),
               ("CG+G25", "corr_gauss", "gaussian_25"),
               ("band+P30", "banding", "poisson_30"),
               ("aniso+G25", "aniso_h", "gaussian_25"),
               ("annular+SP5", "annular_mid", "sp_5pct"),
               ("CG+band", "corr_gauss", "banding")] for p in (0.3, 0.6)]}


def apply_rgb(clean, name, rng):
    im = np.asarray(clean, dtype=np.float64)
    if name in _PAIRS:
        na, nb, p = _PAIRS[name]
        a = _apply_base(im, na, rng)
        b = _apply_base(im, nb, rng)
        m = rng.random(im.shape[:2]) < p
        return np.clip(np.where(m[..., None], a, b), 0, 255)
    return np.clip(_apply_base(im, name, rng), 0, 255)
