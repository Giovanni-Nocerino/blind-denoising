"""Z13, the deployment descriptor, reimplemented standalone for the frozen analysis.

This file is the single definition of the descriptor used by every number in the paper. It is a
verbatim reimplementation of the functionals in `rewrite/src/noisefp/z13.py` plus the assembly and
the scale correction of `rewrite/src/noisefp/z17.py`, with no import from either, so that FINAL/
can be read, rerun and audited without the rest of the repository and without the risk of a later
edit upstream silently changing a published number. `selftest()` proves the two agree.

    Z17 superset, in order
        0-4     marg_var, marg_skew, marg_kurt, sig_slope, spat_rlag01
        5-12    freq_band0..7            fractional radial band energies
        13-16   peak_prom, line_frac, ang_conc, anisotropy

    Z13 = [0,1,2,3,4] + [5,6,7,8] + [13,14,15,16]      the four coarsest radial bands only

    SCALE CORRECTION, part of the descriptor since 17 Sept 2026 and applied everywhere
        marg_var  -> log(marg_var)          spans two orders of magnitude across conditions
        marg_kurt -> asinh(marg_kurt)       exceeds 100 under impulse noise
    Both are monotone and carry no fitted parameter. They are applied BEFORE the per-fold z-score,
    which is the only other transformation the router sees. Without them a handful of conditions
    set the scale of two axes and the Euclidean retrieval is dominated by them.

    python lib/z13_final.py            run the self-test
"""
from __future__ import annotations

import numpy as np

EPS = 1e-8

NAMES17 = (["marg_var", "marg_skew", "marg_kurt", "sig_slope", "spat_rlag01"]
           + [f"freq_band{i}" for i in range(8)]
           + ["peak_prom", "line_frac", "ang_conc", "anisotropy"])

Z13_INDEX = [0, 1, 2, 3, 4, 5, 6, 7, 8, 13, 14, 15, 16]
NAMES13 = [NAMES17[i] for i in Z13_INDEX]

BLOCKS13 = {"marginal": [0, 1, 2], "signal": [3], "spatial": [4],
            "radial": [5, 6, 7, 8], "structural": [9, 10, 11, 12]}

SCALE_CORRECTION = {"marg_var": np.log, "marg_kurt": np.arcsinh}
SCALES = ("none", "log")


# ------------------------------------------------------------------ four-phase residual
def four_phase(plane, stride: int = 2):
    """Four distance-1 differences on the stride x stride block: two horizontal, two vertical."""
    x = np.asarray(plane, dtype=np.float64)
    h = (x.shape[0] // stride) * stride
    w = (x.shape[1] // stride) * stride
    x = x[:h, :w]
    p00, p01 = x[0::stride, 0::stride], x[0::stride, 1::stride]
    p10, p11 = x[1::stride, 0::stride], x[1::stride, 1::stride]
    H = min(p.shape[0] for p in (p00, p01, p10, p11))
    W = min(p.shape[1] for p in (p00, p01, p10, p11))
    p00, p01, p10, p11 = (p[:H, :W] for p in (p00, p01, p10, p11))
    pairs = [(p00, p01), (p10, p11), (p00, p10), (p01, p11)]
    r = [(a - b) / np.sqrt(2.0) for a, b in pairs]
    m = [(a + b) / 2.0 for a, b in pairs]
    return r, m


def _channels(img):
    a = np.asarray(img, dtype=np.float64)
    return [a] if a.ndim == 2 else [a[..., c] for c in range(a.shape[-1])]


# ------------------------------------------------------------------ coordinates 0-12
def _marginal(r):
    mu = r.mean(); var = r.var(); sd = np.sqrt(var) + EPS
    return var, float(np.mean(((r - mu) / sd) ** 3)), float(np.mean(((r - mu) / sd) ** 4) - 3.0)


def _sig_vbins(r, m, n_bins=8):
    mm = m / 255.0
    edges = np.linspace(mm.min(), mm.max() + 1e-8, n_bins + 1)
    idx = np.clip(np.digitize(mm, edges) - 1, 0, n_bins - 1)
    v = np.full(n_bins, np.nan)
    for j in range(n_bins):
        sel = idx == j
        if sel.sum() >= 8:
            v[j] = r[sel].var()
    return np.where(np.isnan(v), r.var(), v)


def _sig_slope(vbins):
    v = np.log(np.clip(vbins, EPS, None)); b = np.arange(len(v), dtype=float)
    return float(((b - b.mean()) * (v - v.mean())).sum() / ((b - b.mean()) ** 2).sum())


def _autocorr01(p):
    r = p - p.mean()
    den = float((r * r).mean()) + 1e-12
    return float((r[:, :-1] * r[:, 1:]).mean() / den)


def _radial_bands(p, n_bands=8):
    r = p - p.mean()
    P = np.abs(np.fft.fftshift(np.fft.fft2(r))) ** 2
    h, w = r.shape; yy, xx = np.indices((h, w))
    rad = np.sqrt((yy - h // 2) ** 2 + (xx - w // 2) ** 2)
    band = np.clip((rad / (rad.max() + 1e-8) * n_bands).astype(int), 0, n_bands - 1)
    e = np.array([P[band == j].sum() if (band == j).any() else 0.0 for j in range(n_bands)])
    return e / (e.sum() + 1e-12)


# ------------------------------------------------------------------ structural block
def _welch(z, ps=128, step=64):
    h, w = z.shape
    if h < ps or w < ps:
        ps = max(min(h, w) // 2 * 2, 16); step = max(ps // 2, 8)
    win = np.hanning(ps)[:, None] * np.hanning(ps)[None, :]
    U = (win ** 2).mean(); acc = None; n = 0
    for i in range(0, h - ps + 1, step):
        for j in range(0, w - ps + 1, step):
            q = z[i:i + ps, j:j + ps]; q = q - q.mean()
            P = np.abs(np.fft.fft2(q * win)) ** 2 / (ps * ps * U)
            acc = P if acc is None else acc + P
            n += 1
    return None if acc is None else acc / max(n, 1)


def _mad(v):
    v = v.ravel(); return 1.4826 * np.median(np.abs(v - np.median(v))) + EPS


def psd_noise(plane, winsor: float = 4.0):
    """S_n from three directional differences, each deconvolved by its own |H_d(f)|^2."""
    x = np.asarray(plane, dtype=np.float64)
    diffs = [(x[:, 1:] - x[:, :-1]) / np.sqrt(2.0),
             (x[1:, :] - x[:-1, :]) / np.sqrt(2.0),
             (x[1:, 1:] - x[:-1, :-1]) / np.sqrt(2.0)]
    Ss, Hs, ps = [], [], None
    for k, r in enumerate(diffs):
        s = _mad(r)
        P = _welch(np.clip(r, -winsor * s, winsor * s))
        if P is None:
            return None, None, None
        ps = P.shape[0]
        f = np.fft.fftfreq(ps); fy, fx = np.meshgrid(f, f, indexing="ij")
        H2 = 2 * np.sin(np.pi * (fx if k == 0 else fy if k == 1 else fx + fy)) ** 2
        Ss.append(P); Hs.append(H2)
    S = sum(H * P for H, P in zip(Hs, Ss)) / (sum(H ** 2 for H in Hs) + 1e-6)
    f = np.fft.fftfreq(ps); fy, fx = np.meshgrid(f, f, indexing="ij")
    return np.where(np.sqrt(fx ** 2 + fy ** 2) < 1e-9, 0.0, S), fy, fx


def structural(plane):
    """peak_prom, line_frac, ang_conc, anisotropy: frequency-invariant functionals of S_n."""
    S, fy, fx = psd_noise(plane)
    if S is None:
        return np.zeros(4)
    rad = np.sqrt(fx ** 2 + fy ** 2); msk = (rad > 0.02) & (rad <= 0.5)
    Sm = np.clip(S[msk], EPS, None); rr = rad[msk]
    med = np.median(Sm)
    peak_prom = float(np.log(Sm.max() / (med + EPS) + EPS))
    k = max(int(0.005 * Sm.size), 1)
    line_frac = float(np.log(np.sort(Sm)[-k:].sum() / (Sm.sum() + EPS) + EPS))
    r0 = rr[Sm.argmax()]; ring = (rr > 0.85 * r0) & (rr < 1.15 * r0)
    ang_conc = float(np.log(Sm[ring].max() / (Sm[ring].mean() + EPS) + EPS)) if ring.sum() > 8 else 0.0
    W = S * msk; tot = W.sum() + EPS
    Mxx = (W * fx * fx).sum() / tot; Myy = (W * fy * fy).sum() / tot; Mxy = (W * fx * fy).sum() / tot
    tr = Mxx + Myy; dt = np.sqrt(max((Mxx - Myy) ** 2 + 4 * Mxy ** 2, 0.0))
    return np.array([peak_prom, line_frac, ang_conc, float(dt / (tr + EPS))])


# ------------------------------------------------------------------ descriptors
def z17(img) -> np.ndarray:
    """The 17-coordinate superset for one image. Accepts (H,W) or (H,W,3) in [0,255]."""
    r_flat, m_flat, planes = [], [], []
    for ch in _channels(img):
        rs, ms = four_phase(ch)
        for r, m in zip(rs, ms):
            r_flat.append(r.ravel()); m_flat.append(m.ravel()); planes.append(r)
    r_all = np.concatenate(r_flat); m_all = np.concatenate(m_flat)
    var, skew, kurt = _marginal(r_all)
    slope = _sig_slope(_sig_vbins(r_all, m_all))
    lag01 = float(np.mean([_autocorr01(p) for p in planes]))
    bands = np.mean([_radial_bands(p) for p in planes], axis=0)
    lum = np.asarray(img, float); lum = lum if lum.ndim == 2 else lum.mean(-1)
    v = np.concatenate([[var, skew, kurt, slope, lag01], bands, structural(lum)])
    return np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)


def scale_correct(Z, names=None, scale="log"):
    """Apply the monotone scale correction to the named coordinates. Refuses a partial one."""
    if scale not in SCALES:
        raise ValueError(f"unknown scale {scale!r}")
    Z = np.array(Z, dtype=float, copy=True)
    if scale == "none":
        return Z
    names = [str(n) for n in (NAMES13 if names is None else names)]
    if Z.shape[-1] != len(names):
        raise ValueError(f"{Z.shape[-1]} coordinates but {len(names)} names")
    for n, fn in SCALE_CORRECTION.items():
        if n not in names:
            raise ValueError(f"{n} is not among the coordinates; refusing a partial correction")
        i = names.index(n)
        if n == "marg_var" and (Z[..., i] <= 0).any():
            raise ValueError("non-positive marg_var; the log is undefined")
        Z[..., i] = fn(Z[..., i])
    return Z


def z13_from_z17(Z17, scale="log"):
    """Slice a Z17 tensor (..., 17) to Z13 and apply the scale correction. The usual entry point:
    the cached tensors are Z17, and nothing about the descriptor needs recomputing to change scale.
    """
    Z17 = np.asarray(Z17, float)
    if Z17.shape[-1] != 17:
        raise ValueError(f"expected a trailing axis of 17, got {Z17.shape}")
    return scale_correct(Z17[..., Z13_INDEX], NAMES13, scale)


def z13(img, scale="log") -> np.ndarray:
    """Z13 of one image, scale-corrected: exactly the vector the router sees before the z-score."""
    return z13_from_z17(z17(img), scale)


def standardize(reference_block, *others):
    """z-score fitted on `reference_block` alone and applied to it and to every other block.

    The protocol standardises on the references of the fold - never on the queries - so this
    function takes the reference block first and refuses to be called the other way round.
    """
    R = np.asarray(reference_block, float)
    flat = R.reshape(-1, R.shape[-1])
    mu, sd = flat.mean(0), flat.std(0)
    sd = np.where(sd == 0, 1.0, sd)
    out = [(R - mu) / sd] + [(np.asarray(o, float) - mu) / sd for o in others]
    return (*out, mu, sd) if others else (out[0], mu, sd)


# ------------------------------------------------------------------ self-test
def selftest(n=6, seed=20260919, atol=1e-12):
    """Prove this file reproduces the repository descriptor bit for bit, where it is available."""
    rng = np.random.default_rng(seed)
    imgs = [np.clip(rng.normal(128, 40, (256, 256, 3)), 0, 255) for _ in range(n // 2)]
    imgs += [np.clip(rng.normal(60, 5, (256, 256, 3))
                     + 30 * np.sin(2 * np.pi * np.arange(256) / 9)[:, None, None], 0, 255)
             for _ in range(n - n // 2)]
    mine = np.stack([z17(im) for im in imgs])

    try:
        import os, sys
        sys.path.insert(0, os.path.join(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__))), "src"))
        from noisefp.z17 import z17 as legacy_z17, NAMES as legacy_names, REPRESENTATIONS
        from noisefp.z17 import SCALE_CORRECTION as legacy_scale
    except Exception as e:                                    # noqa: BLE001
        print(f"[warn] the repository descriptor is not importable ({e}); "
              "the equivalence check was skipped")
        print(f"[ok]   {n} images, 17 coordinates, all finite: {np.isfinite(mine).all()}")
        return mine

    if list(legacy_names) != NAMES17:
        raise AssertionError("coordinate names differ from the repository descriptor")
    if list(REPRESENTATIONS["Z13"]) != Z13_INDEX:
        raise AssertionError(f"Z13 index differs: {REPRESENTATIONS['Z13']} vs {Z13_INDEX}")
    if set(legacy_scale) != set(SCALE_CORRECTION) or \
       any(legacy_scale[k].__name__ != SCALE_CORRECTION[k].__name__ for k in legacy_scale):
        raise AssertionError("the scale correction differs from the repository descriptor")
    theirs = np.stack([legacy_z17(im) for im in imgs])
    d = np.abs(mine - theirs).max()
    if not (d <= atol):
        j = int(np.abs(mine - theirs).max(0).argmax())
        raise AssertionError(f"descriptors differ by {d:.3e}, worst coordinate {NAMES17[j]}")
    print(f"[ok] names, Z13 index and scale correction identical to the repository")
    print(f"[ok] {n} images: max |this - repository| = {d:.2e} over 17 coordinates")
    print(f"[ok] Z13 = {NAMES13}")
    return mine


if __name__ == "__main__":
    selftest()
