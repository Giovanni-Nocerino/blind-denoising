"""Z13 - a 13-coordinate noise descriptor.

    y = x + sigma(x) * eps,   sigma^2(x) = b + a x + c x^2,   eps ~ (0,1) with PSD S_eps(f)

Nine coordinates estimate amplitude, marginal law, intensity dependence and the coarse radial
profile from a four-phase residual. Four coordinates describe the structure of S_eps through
functionals that are INVARIANT to the frequency at which that structure sits, estimated by
combining three directional differences, each deconvolved by its own |H_d(f)|^2.

Identifiability: a single directional difference has a null space along a line of frequencies
(|H_d|^2 vanishes there), so the noise PSD cannot be recovered from it. Two non-collinear
differences identify S_n everywhere except DC.
"""
from __future__ import annotations
import numpy as np

EPS = 1e-8
NAMES = ["marg_var", "marg_skew", "marg_kurt", "sig_slope", "spat_rlag01",
         "freq_band0", "freq_band1", "freq_band2", "freq_band3",
         "peak_prom", "line_frac", "ang_conc", "anisotropy"]
BLOCKS = {"marginal": [0, 1, 2], "signal": [3], "spatial": [4],
          "radial": [5, 6, 7, 8], "structural": [9, 10, 11, 12]}


# --------------------------------------------------------------- four-phase residual
def four_phase(plane, stride: int = 2):
    """Four distance-1 differences on the stride x stride block: two horizontal, two vertical.

    Pooling both orientations symmetrises the signal leakage and, unlike a single pair,
    leaves no noise component unobserved.
    """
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


# --------------------------------------------------------------- coordinates 0-8
def _marginal(r):
    """Scale and shape of the residual's marginal law."""
    mu = r.mean(); var = r.var(); sd = np.sqrt(var) + EPS
    return var, float(np.mean(((r - mu) / sd) ** 3)), float(np.mean(((r - mu) / sd) ** 4) - 3.0)


def _sig_vbins(r, m, n_bins=8):
    """Conditional variance of the residual, binned by local mean intensity."""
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
    """Least-squares slope of log Var(r | intensity): a model-free stand-in for the NLF slope."""
    v = np.log(np.clip(vbins, EPS, None)); b = np.arange(len(v), dtype=float)
    return float(((b - b.mean()) * (v - v.mean())).sum() / ((b - b.mean()) ** 2).sum())


def _autocorr01(p):
    """Normalised lag-(0,1) autocorrelation on the residual lattice."""
    r = p - p.mean()
    den = float((r * r).mean()) + 1e-12
    return float((r[:, :-1] * r[:, 1:]).mean() / den)


def _radial_bands(p, n_bands=8):
    """Fractional radial power spectrum of a residual plane, DC removed."""
    r = p - p.mean()
    P = np.abs(np.fft.fftshift(np.fft.fft2(r))) ** 2
    h, w = r.shape; yy, xx = np.indices((h, w))
    rad = np.sqrt((yy - h // 2) ** 2 + (xx - w // 2) ** 2)
    band = np.clip((rad / (rad.max() + 1e-8) * n_bands).astype(int), 0, n_bands - 1)
    e = np.array([P[band == j].sum() if (band == j).any() else 0.0 for j in range(n_bands)])
    return e / (e.sum() + 1e-12)


# --------------------------------------------------------------- structural block 9-12
def _welch(z, ps=128, step=64):
    """Welch periodogram: Hann-windowed patches, averaged. Cuts the variance of a single FFT."""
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
    """Estimate S_n by combining three directional differences.

    Each periodogram is divided by its own transfer function |H_d(f)|^2 and the three are
    recombined with inverse-variance weights, so the estimate is defined everywhere but DC.
    The residual is winsorised first so impulsive outliers do not flood every band.
    """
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
    """Four frequency-invariant functionals of the noise PSD.

    peak_prom   how far the strongest bin stands above the median      -> a narrow peak exists
    line_frac   share of energy in the strongest 0.5% of bins          -> how concentrated it is
    ang_conc    peak-to-mean over the annulus at the peak radius       -> a line, not a ring
    anisotropy  (l1 - l2) / (l1 + l2) of the PSD second-moment tensor  -> directionality, no direction
    """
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


# --------------------------------------------------------------- descriptor
def z13(img) -> np.ndarray:
    """Full 13-D descriptor of one image. Accepts (H,W) or (H,W,3) in [0,255]."""
    chans = _channels(img)
    r_flat, m_flat, planes = [], [], []
    for ch in chans:
        rs, ms = four_phase(ch)
        for r, m in zip(rs, ms):
            r_flat.append(r.ravel()); m_flat.append(m.ravel()); planes.append(r)
    r_all = np.concatenate(r_flat); m_all = np.concatenate(m_flat)
    var, skew, kurt = _marginal(r_all)
    slope = _sig_slope(_sig_vbins(r_all, m_all))
    lag01 = float(np.mean([_autocorr01(p) for p in planes]))
    bands = np.mean([_radial_bands(p) for p in planes], axis=0)[:4]
    lum = np.asarray(img, float); lum = lum if lum.ndim == 2 else lum.mean(-1)
    v = np.concatenate([[var, skew, kurt, slope, lag01], bands, structural(lum)])
    return np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)


def z13_batch(imgs) -> np.ndarray:
    return np.stack([z13(im) for im in imgs])
