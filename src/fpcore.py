"""
fpcore.py — apparatus for the fingerprint / zero-training-zoo study.

Everything here is reimplemented from the descriptions in the project docs.
It is NOT byte-identical to the original `fingerprint.py`; see NOTE in the notebook.
Grayscale, float images in [0, 255].
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy import signal as sps
from scipy.stats import skew, kurtosis

EPS = 1e-8

# ----------------------------------------------------------------------------------
# 1. NOISE CONDITIONS
# ----------------------------------------------------------------------------------

def _renorm(n: np.ndarray, target_std: float) -> np.ndarray:
    n = n - n.mean()
    return n / (n.std() + EPS) * target_std


def _corr_noise(shape, rng, std, sig_y, sig_x):
    """Spatially correlated Gaussian field, renormalised to `std`."""
    w = rng.normal(0.0, 1.0, shape)
    f = ndi.gaussian_filter(w, sigma=(sig_y, sig_x), mode="wrap")
    return _renorm(f, std)


def n_gaussian(sigma):
    return lambda x, rng: x + rng.normal(0.0, sigma, x.shape)


def n_laplacian(sigma):
    b = sigma / np.sqrt(2.0)
    return lambda x, rng: x + rng.laplace(0.0, b, x.shape)


def n_uniform(sigma):
    h = sigma * np.sqrt(3.0)
    return lambda x, rng: x + rng.uniform(-h, h, x.shape)


def n_poisson(peak):
    def f(x, rng):
        lam = np.clip(x, 0, None) / 255.0 * peak
        return rng.poisson(lam).astype(np.float64) / peak * 255.0
    return f


def n_speckle(sigma):
    return lambda x, rng: x * (1.0 + rng.normal(0.0, sigma, x.shape))


def n_saltpepper(p):
    def f(x, rng):
        y = x.copy()
        u = rng.random(x.shape)
        y[u < p / 2] = 0.0
        y[(u >= p / 2) & (u < p)] = 255.0
        return y
    return f


def n_corr_gauss(sigma, length):
    """`length` = correlation length in pixels; implemented as an isotropic
    Gaussian blur of white noise with kernel std = length/2, renormalised."""
    s = length / 2.0
    return lambda x, rng: x + _corr_noise(x.shape, rng, sigma, s, s)


def n_banding(amp, period, vertical=False):
    def f(x, rng):
        h, w = x.shape
        if vertical:
            k = np.arange(w)[None, :]
        else:
            k = np.arange(h)[:, None]
        phase = rng.uniform(0, 2 * np.pi)
        return x + amp * np.sin(2 * np.pi * k / period + phase)
    return f


def n_aniso(sigma, corr_x, corr_y):
    return lambda x, rng: x + _corr_noise(
        x.shape, rng, sigma, corr_y / 2.0, corr_x / 2.0)


def n_annular(sigma, f0, bw=0.04):
    """Noise whose energy sits in a ring at radial frequency f0."""
    def f(x, rng):
        h, w = x.shape
        wn = rng.normal(0.0, 1.0, (h, w))
        fy, fx = np.meshgrid(np.fft.fftfreq(h), np.fft.fftfreq(w), indexing="ij")
        r = np.sqrt(fy ** 2 + fx ** 2)
        ring = np.exp(-((r - f0) ** 2) / (2 * bw ** 2))
        n = np.real(np.fft.ifft2(np.fft.fft2(wn) * ring))
        return x + _renorm(n, sigma)
    return f


def n_mix(fa, fb, p):
    """Spatial pixel-mask mixture: each pixel takes noise A w.p. p, else B.
    Matches the `np.where(rng.random(shape) < p, a, b)` construction."""
    def f(x, rng):
        a, b = fa(x, rng), fb(x, rng)
        m = rng.random(x.shape) < p
        return np.where(m, a, b)
    return f


# --- the 14 calibration ("library") conditions ------------------------------------
LIBRARY = {
    "gaussian_15":  n_gaussian(15),
    "gaussian_25":  n_gaussian(25),
    "gaussian_50":  n_gaussian(50),
    "laplacian_25": n_laplacian(25),
    "uniform_25":   n_uniform(25),
    "poisson_30":   n_poisson(30),
    "poisson_10":   n_poisson(10),
    "speckle_10":   n_speckle(0.10),
    "speckle_20":   n_speckle(0.20),
    "sp_5pct":      n_saltpepper(0.05),
    "corr_gauss":   n_corr_gauss(25, 3),
    "banding":      n_banding(20, 10),
    "aniso_h":      n_aniso(25, 8, 1),
    "annular_mid":  n_annular(25, 0.25),
}

# --- 12 unseen severities / variants ----------------------------------------------
SEVERITY = {
    "gaussian_35":    n_gaussian(35),
    "poisson_20":     n_poisson(20),
    "speckle_15":     n_speckle(0.15),
    "sp_8pct":        n_saltpepper(0.08),
    "corr_gauss_l5":  n_corr_gauss(25, 5),
    "corr_gauss_l8":  n_corr_gauss(25, 8),
    "banding_p14":    n_banding(20, 14),
    "banding_vert":   n_banding(20, 10, vertical=True),
    "aniso_v":        n_aniso(25, 1, 8),
    "aniso_h_long":   n_aniso(25, 16, 1),
    "annular_lo":     n_annular(25, 0.10),
    "annular_hi":     n_annular(25, 0.40),
}

# --- 14 compositions: 7 pairs x p in {0.3, 0.6} -----------------------------------
# Mixtures are declared by the NAMES of their two library components, not by the callables, so
# that the composition is inspectable. Anything that needs to know which mechanisms a condition
# contains must read `MIXTURE_COMPONENTS` rather than pattern-match the condition name: the names
# are display labels ("G25+SP5_p03"), they are not a machine-readable spec, and matching on them
# is how `speckle_15` once got classified as impulse noise.
_PAIRS = [
    ("G25+P30",     "gaussian_25", "poisson_30"),
    ("G25+SP5",     "gaussian_25", "sp_5pct"),
    ("CG+G25",      "corr_gauss",  "gaussian_25"),
    ("band+P30",    "banding",     "poisson_30"),
    ("aniso+G25",   "aniso_h",     "gaussian_25"),
    ("annular+SP5", "annular_mid", "sp_5pct"),
    ("CG+band",     "corr_gauss",  "banding"),
]
MIXTURE = {f"{nm}_p{int(p*10):02d}": n_mix(LIBRARY[a], LIBRARY[b], p)
           for nm, a, b in _PAIRS for p in (0.3, 0.6)}
#: mixture name -> the two LIBRARY conditions it is built from. Single source of truth for masks.
MIXTURE_COMPONENTS = {f"{nm}_p{int(p*10):02d}": (a, b)
                      for nm, a, b in _PAIRS for p in (0.3, 0.6)}

CONDITIONS = {**LIBRARY, **SEVERITY, **MIXTURE}
COND_NAMES = list(CONDITIONS)
LIB_NAMES = list(LIBRARY)
NOVEL_NAMES = list(SEVERITY) + list(MIXTURE)

# Mechanism family of each condition -- used for the within/across-family test.
FAMILY = {}
for _c in COND_NAMES:
    if "+" in _c:
        FAMILY[_c] = "mixture"
    elif _c.startswith(("gaussian", "laplacian", "uniform")):
        FAMILY[_c] = "additive"
    elif _c.startswith(("poisson", "speckle")):
        FAMILY[_c] = "signal_dep"
    elif _c.startswith("sp_"):
        FAMILY[_c] = "impulse"
    elif _c.startswith(("banding", "annular")):
        FAMILY[_c] = "periodic"
    else:
        FAMILY[_c] = "correlated"


def apply_condition(clean: np.ndarray, name: str, rng) -> np.ndarray:
    return np.clip(CONDITIONS[name](clean.astype(np.float64), rng), 0, 255)


# ----------------------------------------------------------------------------------
# 2. FINGERPRINT
# ----------------------------------------------------------------------------------

ML_LAGS = (2, 3, 4, 6, 8, 12)


def _polyphase(x):
    """Stage 1: adjacent polyphase pair -> residual r and local mean m."""
    a = x[0::2, 0::2]
    b = x[0::2, 1::2]
    n = min(a.shape[1], b.shape[1])
    a, b = a[:, :n], b[:, :n]
    r = (a - b) / np.sqrt(2.0)
    m = (a + b) / 2.0
    return r.ravel(), m.ravel()


def _block1_marginal(r):
    """11 features: 1 scale + 10 shape (standardised quantiles + moments)."""
    v = float(np.var(r))
    s = np.sqrt(v) + EPS
    q = np.quantile(r, [0.01, 0.05, 0.10, 0.25, 0.75, 0.90, 0.95, 0.99]) / s
    return np.concatenate([[np.log(v + EPS), skew(r), kurtosis(r, fisher=True)], q])


def _block2_signal(r, m, nbin=8):
    """11 features: 8 binned log-variances + quadratic fit [a, b, c]."""
    edges = np.quantile(m, np.linspace(0, 1, nbin + 1))
    edges[-1] += 1e-6
    idx = np.clip(np.digitize(m, edges[1:-1]), 0, nbin - 1)
    vs, cs = np.zeros(nbin), np.zeros(nbin)
    for k in range(nbin):
        sel = idx == k
        vs[k] = np.var(r[sel]) if sel.sum() > 8 else np.nan
        cs[k] = np.mean(m[sel]) if sel.sum() > 0 else np.nan
    ok = ~np.isnan(vs)
    if ok.sum() >= 3:
        c2, c1, c0 = np.polyfit(cs[ok] / 255.0, vs[ok], 2)
    else:
        c2 = c1 = c0 = 0.0
    vs = np.where(ok, vs, np.nanmean(vs) if ok.any() else 0.0)
    gm = np.exp(np.mean(np.log(vs + EPS)))
    return np.concatenate([np.log(vs / (gm + EPS) + EPS),
                           [np.sign(c0) * np.log1p(abs(c0)),
                            np.sign(c1) * np.log1p(abs(c1)),
                            np.sign(c2) * np.log1p(abs(c2))]])


def _block3_spatial(r2):
    """5 features: normalised autocorrelation of the residual on the
    stride-2 polyphase lattice. Aliased by construction -- see notebook note."""
    z = r2 - r2.mean()
    d = np.sum(z * z) + EPS
    out = []
    for dy, dx in [(0, 1), (1, 0), (1, 1), (0, 2), (2, 0)]:
        za = z[dy:, dx:]
        zb = z[:z.shape[0] - dy if dy else None, :z.shape[1] - dx if dx else None]
        out.append(float(np.sum(za * zb) / d))
    return np.array(out)


def _block4_spectral(r2, nbin=8):
    """8 features: log radial power spectrum of the residual, sum-normalised."""
    z = r2 - r2.mean()
    P = np.abs(np.fft.fft2(z)) ** 2
    h, w = z.shape
    fy, fx = np.meshgrid(np.fft.fftfreq(h), np.fft.fftfreq(w), indexing="ij")
    rad = np.sqrt(fy ** 2 + fx ** 2)
    edges = np.linspace(0, 0.71, nbin + 1)
    out = []
    for k in range(nbin):
        sel = (rad >= edges[k]) & (rad < edges[k + 1])
        out.append(P[sel].mean() if sel.any() else 0.0)
    out = np.array(out)
    return np.log(out / (out.sum() + EPS) + EPS)


def _robust_V(x, d, axis):
    """V(d) = (1.4826 * MAD[x_i - x_{i+d}])^2 / 2 -- the robust variogram."""
    diff = (x[:, d:] - x[:, :-d]) if axis == 1 else (x[d:, :] - x[:-d, :])
    diff = diff.ravel()
    mad = np.median(np.abs(diff - np.median(diff))) * 1.4826
    return (mad ** 2) / 2.0


def _block5_multilag(x, lags=ML_LAGS):
    """17 features on the ORIGINAL pixel grid -- no polyphase, no aliasing.
    1 level + 6 h-ratios + 6 v-ratios + 2 anisotropy + rise + dip."""
    ds = (1,) + tuple(lags)
    Vh = np.array([_robust_V(x, d, 1) for d in ds])
    Vv = np.array([_robust_V(x, d, 0) for d in ds])
    lh = np.log(Vh + EPS) - np.log(Vh[0] + EPS)
    lv = np.log(Vv + EPS) - np.log(Vv[0] + EPS)
    level = 0.5 * (np.log(Vh[0] + EPS) + np.log(Vv[0] + EPS))
    aniso1 = float(np.log(Vh[0] + EPS) - np.log(Vv[0] + EPS))
    aniso2 = float(np.mean(np.log(Vh + EPS) - np.log(Vv + EPS)))
    iso = 0.5 * (lh + lv)
    rise = float(iso.max())
    runmax = np.maximum.accumulate(iso)
    dip = float((iso - runmax).min())
    return np.concatenate([[level], lh[1:], lv[1:], [aniso1, aniso2, rise, dip]])


BLOCK_SPEC = [("M", 11), ("S", 11), ("A", 5), ("F", 8), ("L", 17)]
BLOCK_SLICES, _o = {}, 0
for _k, _n in BLOCK_SPEC:
    BLOCK_SLICES[_k] = slice(_o, _o + _n)
    _o += _n
N_FEAT = _o  # 52

FEATURE_NAMES = (
    [f"marg_{i}" for i in range(11)] + [f"sig_{i}" for i in range(11)] +
    [f"spat_{i}" for i in range(5)] + [f"freq_{i}" for i in range(8)] +
    ["ml_level"] + [f"ml_h_r{d}" for d in ML_LAGS] + [f"ml_v_r{d}" for d in ML_LAGS] +
    ["ml_aniso1", "ml_aniso2", "ml_rise", "ml_dip"]
)
assert len(FEATURE_NAMES) == N_FEAT == 52


def fingerprint(x: np.ndarray) -> np.ndarray:
    """Full 52-D vector: [M(11) S(11) A(5) F(8) L(17)]. Subset it downstream."""
    x = np.asarray(x, dtype=np.float64)
    r1, m1 = _polyphase(x)
    r2 = ((x[0::2, 0::2] - x[0::2, 1::2]) / np.sqrt(2.0))
    f = np.concatenate([
        _block1_marginal(r1),
        _block2_signal(r1, m1),
        _block3_spatial(r2),
        _block4_spectral(r2),
        _block5_multilag(x),
    ])
    return np.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0)


def subset(X: np.ndarray, blocks: str) -> np.ndarray:
    """blocks e.g. 'MSAF' (the published 35), 'MSL' (replace spatial+freq)."""
    return np.concatenate([X[..., BLOCK_SLICES[b]] for b in blocks], axis=-1)


def subset_names(blocks: str):
    out = []
    for b in blocks:
        sl = BLOCK_SLICES[b]
        out += FEATURE_NAMES[sl]
    return out


# ----------------------------------------------------------------------------------
# 3. FLAT-PATCH SELECTION  (the leakage experiment)
# ----------------------------------------------------------------------------------

def _patches(x, ps, stride):
    h, w = x.shape
    for i in range(0, h - ps + 1, stride):
        for j in range(0, w - ps + 1, stride):
            yield x[i:i + ps, j:j + ps]


def flatness_scores(patches, mode="lowpass", down=4):
    """Lower score = flatter.

    'grad'    : mean |Sobel| on the noisy patch. Confounded by the noise itself --
                structured noise reads as texture, so this rejects exactly the
                conditions we most need to characterise. Included as the naive control.
    'lowpass' : box-downsample by `down` first, then |Sobel|. Content edges survive
                averaging; zero-mean noise largely does not. Much less confounded.
    """
    out = []
    for p in patches:
        if mode == "lowpass":
            k = down
            h, w = (p.shape[0] // k) * k, (p.shape[1] // k) * k
            q = p[:h, :w].reshape(h // k, k, w // k, k).mean(axis=(1, 3))
        else:
            q = p
        gy = ndi.sobel(q, axis=0)
        gx = ndi.sobel(q, axis=1)
        out.append(float(np.mean(np.hypot(gy, gx))))
    return np.array(out)


def gated_fingerprint(x, keep_frac=1.0, ps=64, stride=32, mode="lowpass",
                      min_patches=4):
    """Fingerprint from the flattest `keep_frac` of patches, averaged.

    keep_frac = 1.0 with ps >= image size reduces to the whole-image fingerprint.
    Returns (fingerprint, mean_flatness_of_kept, n_kept).
    """
    if keep_frac >= 1.0 and ps >= min(x.shape):
        return fingerprint(x), np.nan, 1
    ps = min(ps, min(x.shape))
    pl = list(_patches(x, ps, stride))
    if not pl:
        return fingerprint(x), np.nan, 1
    sc = flatness_scores(pl, mode=mode)
    k = max(min_patches, int(round(keep_frac * len(pl))))
    k = min(k, len(pl))
    keep = np.argsort(sc)[:k]
    F = np.stack([fingerprint(pl[i]) for i in keep])
    return F.mean(0), float(sc[keep].mean()), int(k)


# ----------------------------------------------------------------------------------
# 4. THE ZOO  (no training anywhere)
# ----------------------------------------------------------------------------------

def _sk(fn):
    """Wrap a skimage denoiser that wants [0,1] float."""
    def g(y):
        return np.clip(fn(y / 255.0) * 255.0, 0, 255)
    return g


def _notch(y, n_std=3.5, protect=0.06):
    """Blind FFT notch: suppress isolated spectral peaks that stand well above a
    smoothed local background. The one zoo member that does NOT assume pixel-wise
    independence -- included deliberately (see notebook §7)."""
    F = np.fft.fft2(y - y.mean())
    P = np.abs(F)
    bg = ndi.median_filter(P, size=7)
    resid = P - bg
    s = resid.std() + EPS
    h, w = y.shape
    fy, fx = np.meshgrid(np.fft.fftfreq(h), np.fft.fftfreq(w), indexing="ij")
    rad = np.sqrt(fy ** 2 + fx ** 2)
    mask = (resid > n_std * s) & (rad > protect)
    F[mask] = bg[mask] * np.exp(1j * np.angle(F[mask]))
    return np.clip(np.real(np.fft.ifft2(F)) + y.mean(), 0, 255)


def _guard(fn):
    """A classical denoiser can fail outright on noise it was never meant for
    (e.g. wavelet sigma estimation on a purely periodic field, Wiener on a
    zero-variance window). Falling back to the input is the honest score for
    'this member has nothing to offer here' -- it is not silent error hiding,
    because the fallback count is reported."""
    def g(y):
        try:
            out = fn(y)
        except Exception:
            _guard.fails += 1
            return y
        out = np.asarray(out, dtype=np.float64)
        if not np.isfinite(out).all():
            _guard.fails += 1
            return y
        return out
    return g


_guard.fails = 0


def build_zoo(fast=False):
    """Structure-scale specialists + mechanism-diverse members. No training."""
    from skimage.restoration import (denoise_bilateral, denoise_nl_means,
                                     denoise_tv_chambolle, denoise_wavelet)
    z = {
        # --- structure-scale specialists: these are what the multi-lag block
        #     would have to earn its keep by distinguishing between ---------------
        "gauss_s0.6":  lambda y: ndi.gaussian_filter(y, 0.6),
        "gauss_s1.2":  lambda y: ndi.gaussian_filter(y, 1.2),
        "gauss_s2.4":  lambda y: ndi.gaussian_filter(y, 2.4),
        # --- impulse mechanism -------------------------------------------------
        "median_3":    lambda y: ndi.median_filter(y, size=3),
        "median_5":    lambda y: ndi.median_filter(y, size=5),
        # --- edge-preserving / variational --------------------------------------
        "tv_0.05":     _sk(lambda u: denoise_tv_chambolle(u, weight=0.05)),
        "tv_0.15":     _sk(lambda u: denoise_tv_chambolle(u, weight=0.15)),
        "wavelet":     _sk(lambda u: denoise_wavelet(u, method="BayesShrink",
                                                     mode="soft",
                                                     rescale_sigma=True)),
        "bilateral":   _sk(lambda u: denoise_bilateral(u, sigma_color=0.10,
                                                       sigma_spatial=3)),
        "wiener_5":    lambda y: np.clip(sps.wiener(y, 5), 0, 255),
        # --- the mechanism that escapes the independence assumption -------------
        "notch":       _notch,
    }
    if not fast:
        z.update({
            "nlm_p5":  _sk(lambda u: denoise_nl_means(u, patch_size=5,
                                                      patch_distance=6, h=0.08,
                                                      fast_mode=True)),
            "nlm_p9":  _sk(lambda u: denoise_nl_means(u, patch_size=9,
                                                      patch_distance=6, h=0.08,
                                                      fast_mode=True)),
        })
        try:
            import bm3d
            z["bm3d_s15"] = lambda y: np.clip(
                bm3d.bm3d(y / 255.0, 15 / 255.0) * 255.0, 0, 255)
            z["bm3d_s30"] = lambda y: np.clip(
                bm3d.bm3d(y / 255.0, 30 / 255.0) * 255.0, 0, 255)
        except Exception:
            pass
    return {k: _guard(v) for k, v in z.items()}


# --- mechanism family of each zoo member (for the within/across-family test) ------
ZOO_FAMILY = {
    "gauss_s0.6": "linear_smooth", "gauss_s1.2": "linear_smooth",
    "gauss_s2.4": "linear_smooth", "wiener_5": "linear_smooth",
    "median_3": "rank", "median_5": "rank",
    "tv_0.05": "variational", "tv_0.15": "variational",
    "bilateral": "variational",
    "wavelet": "transform", "bm3d_s15": "transform", "bm3d_s30": "transform",
    "nlm_p5": "nonlocal", "nlm_p9": "nonlocal",
    "notch": "spectral",
}


# ----------------------------------------------------------------------------------
# 5. METRICS
# ----------------------------------------------------------------------------------

def psnr(a, b):
    m = np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)
    return 100.0 if m < 1e-12 else 10.0 * np.log10(255.0 ** 2 / m)


# ----------------------------------------------------------------------------------
# 6. THE DESCRIPTOR  (a priori: one term per term of the canonical noise model)
# ----------------------------------------------------------------------------------

DESCRIPTOR_13 = {
    "marg_var":    "b  -- constant Gaussian component            (Foi et al. 2008)",
    "marg_skew":   "asymmetry of the marginal of xi",
    "marg_kurt":   "tail weight of the marginal of xi",
    "sig_slope":   "a  -- Poissonian component, slope of Var(r|m)  (Foi et al. 2008)",
    "spat_rlag01": "spatial correlation at the adjacent lag",
    "freq_band0..7": "the PSD -- a FUNCTION, not a scalar          (Makinen/Azzari/Foi)",
}
# Why 8 spectral numbers and not 1: the correlated-noise literature states the PSD
# fully characterises stationary Gaussian noise, so compressing it to a summary is a
# deliberate approximation. Measured cost of that approximation, church, both zoos:
#   1 spectral number : classical 66.5% recovered / trained 55.5%
#   8 spectral bands  : classical 59.7%          / trained 63.8%
# The trained zoo has specialists bound to specific spectral signatures; the classical
# zoo's notch filter is spectrum-agnostic. Hence the full profile is kept.
# 13 features vs all 35: classical +0.006 dB [-0.057,+0.064], trained -0.007 [-0.123,+0.101].

_SIG_VBINS = list(range(14, 22))
_FREQ = list(range(27, 35))


def sig_slope(X35):
    """Least-squares slope of log Var(r | brightness) against the brightness bin.
    A model-free stand-in for Foi's `a`, more robust than the fitted coefficient."""
    v = np.clip(np.asarray(X35)[..., _SIG_VBINS], EPS, None)
    b = np.arange(v.shape[-1], dtype=float)
    lv = np.log(v)
    return (((b - b.mean()) * (lv - lv.mean(-1, keepdims=True))).sum(-1)
            / ((b - b.mean()) ** 2).sum())


def descriptor13(X35):
    """(..., 35) -> (..., 13). Input is the raw `fingerprint.py` vector."""
    X35 = np.asarray(X35)
    cols = [X35[..., 1], X35[..., 2], X35[..., 3],          # var, skew, kurt
            sig_slope(X35), X35[..., 22]]                    # slope, spat_rlag01
    return np.stack(cols + [X35[..., j] for j in _FREQ], axis=-1)


DESCRIPTOR13_NAMES = (["marg_var", "marg_skew", "marg_kurt", "sig_slope", "spat_rlag01"]
                      + [f"freq_band{j}" for j in range(8)])
