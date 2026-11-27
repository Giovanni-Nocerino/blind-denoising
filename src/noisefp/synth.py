"""Parametric noise generators with explicit physical parameters.

RGB convention: impulse and banding are spatial patterns that hit the whole pixel, so one 2-D
realisation is shared across channels; everything else is independent per channel.
"""
from __future__ import annotations
import numpy as np

SHARED = ("impulse", "banding")

# Reference value and plausible sweep range for every parameter of every family.
FAMILIES = {
    "gaussian":    {"sigma": (25.0, (10.0, 50.0))},
    "laplacian":   {"sigma": (25.0, (10.0, 50.0))},
    "uniform":     {"sigma": (25.0, (10.0, 50.0))},
    "poisson":     {"peak": (30.0, (8.0, 60.0))},
    "speckle":     {"sigma": (0.10, (0.04, 0.25))},
    "impulse":     {"p": (0.05, (0.01, 0.12))},
    "correlated":  {"sigma": (25.0, (10.0, 50.0)), "length": (3.0, (1.5, 8.0))},
    "banding":     {"amp": (20.0, (8.0, 40.0)), "period": (10.0, (5.0, 30.0)),
                    "orient": (0.0, (0.0, 1.0))},
    "anisotropic": {"sigma": (25.0, (10.0, 50.0)), "corr_x": (8.0, (1.0, 16.0)),
                    "corr_y": (1.0, (1.0, 16.0))},
    "annular":     {"sigma": (25.0, (10.0, 50.0)), "f0": (0.25, (0.08, 0.42)),
                    "bw": (0.04, (0.02, 0.10))},
}


def _renorm(n, target):
    s = n.std()
    return n * (target / s) if s > 1e-12 else n


def _corr_field(shape, rng, std, sig_y, sig_x):
    from scipy import ndimage as ndi
    n = ndi.gaussian_filter(rng.normal(0.0, 1.0, shape), (sig_y, sig_x))
    return _renorm(n, std)


def _plane(family, p, shape, rng):
    """One 2-D additive noise field for the given family and parameters."""
    h, w = shape
    if family == "gaussian":   return rng.normal(0.0, p["sigma"], shape)
    if family == "laplacian":  return rng.laplace(0.0, p["sigma"] / np.sqrt(2.0), shape)
    if family == "uniform":    return rng.uniform(-1, 1, shape) * (p["sigma"] * np.sqrt(3.0))
    if family == "correlated": return _corr_field(shape, rng, p["sigma"], p["length"], p["length"])
    if family == "anisotropic":
        return _corr_field(shape, rng, p["sigma"], p["corr_y"] / 2.0, p["corr_x"] / 2.0)
    if family == "annular":
        wn = rng.normal(0.0, 1.0, shape)
        fy, fx = np.meshgrid(np.fft.fftfreq(h), np.fft.fftfreq(w), indexing="ij")
        r = np.sqrt(fy ** 2 + fx ** 2)
        ring = np.exp(-((r - p["f0"]) ** 2) / (2 * p["bw"] ** 2))
        return _renorm(np.real(np.fft.ifft2(np.fft.fft2(wn) * ring)), p["sigma"])
    if family == "banding":
        vertical = p["orient"] >= 0.5           # vertical stripes vary along the column index
        k = np.arange(w)[None, :] if vertical else np.arange(h)[:, None]
        return p["amp"] * np.sin(2 * np.pi * k / p["period"] + rng.uniform(0, 2 * np.pi)) \
               * np.ones(shape)
    raise KeyError(family)


def apply_noise(clean, family: str, params: dict, rng) -> np.ndarray:
    """clean: (H,W,3) or (H,W) in [0,255]. Returns the noisy image, clipped to range."""
    im = np.asarray(clean, dtype=np.float64)
    gray = im.ndim == 2
    shape = im.shape[:2]
    if family == "poisson":                      # photon counting: variance grows with intensity
        peak = params["peak"]
        return np.clip(rng.poisson(np.clip(im, 0, None) / 255.0 * peak) / peak * 255.0, 0, 255)
    if family == "speckle":                      # multiplicative: variance grows with intensity^2
        s = params["sigma"]
        if gray:
            return np.clip(im * (1.0 + rng.normal(0.0, s, shape)), 0, 255)
        return np.clip(im * (1.0 + np.stack([rng.normal(0.0, s, shape) for _ in range(3)], -1)), 0, 255)
    if family == "impulse":                      # salt and pepper, mask shared across channels
        m = rng.random(shape)
        out = im.copy(); p = params["p"]
        out[m < p / 2] = 0.0
        out[m > 1 - p / 2] = 255.0
        return np.clip(out, 0, 255)
    if family in SHARED or gray:
        n = _plane(family, params, shape, rng)
        return np.clip(im + (n if gray else n[..., None]), 0, 255)
    n = np.stack([_plane(family, params, shape, rng) for _ in range(3)], -1)
    return np.clip(im + n, 0, 255)


def reference_params(family: str) -> dict:
    return {k: v[0] for k, v in FAMILIES[family].items()}


def sweep_values(family: str, param: str, n: int) -> np.ndarray:
    lo, hi = FAMILIES[family][param][1]
    return np.linspace(lo, hi, n)


def flat_image(shape=(256, 256), level=128.0, rgb=True):
    a = np.full(shape, level)
    return np.stack([a] * 3, -1) if rgb else a


def ramp_image(shape=(256, 256), rgb=True):
    """Intensity ramp, useful when probing intensity dependence (Poisson, speckle)."""
    a = np.tile(np.linspace(10, 245, shape[1])[None, :], (shape[0], 1))
    return np.stack([a] * 3, -1) if rgb else a
