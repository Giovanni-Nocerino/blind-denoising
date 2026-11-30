#!/usr/bin/env python3
"""A library of candidate noise statistics for the descriptor search. PRIVATE, post-freeze (30 Nov 2026).

Every statistic is physically interpretable, CPU, deterministic, no training, and written as an
EXCESS over what white noise of the same level would give (0 for white noise at any level), unless
it is a level itself. Common machinery: despiked channels (impulses replaced by the 3x3 median),
orthonormal Haar bands (white noise has the same variance in every band, orientation and scale), flat
mask (half of the blocks with the lowest scene gradient), robust variances (MAD^2).

Groups:
  level      log_sigma (white level), imp_frac, clip_frac
  marginal   tail_99, tail_90 (robust tail width of the flat diagonal detail against the Gaussian value:
             >0 heavy tails, laplacian; <0 light tails, uniform)
  signal     nlf_lin, nlf_quad (noise-level-function shares at mid-grey: Poisson, speckle)
  scale      tilt_d2, tilt_d3 (diagonal), tilt_r3, tilt_c3 (row- and column-difference bands, level 3)
  direction  row_exc, col_exc (level 1), dir3 (log row/col band ratio at level 3)
  spectrum   rad1..rad4 (radial power of the windowed residual in four octave bands over the top band),
             ang_conc (share of power in the top 1 percent of frequencies), axis_exc (power on the two
             frequency axes over their neighbours: row or column patterns), ring_peak (largest radial
             bump over a smooth radial fit: annular)
  colour     chan_corr (mean correlation of the flat diagonal detail between channels: independent
             per-channel noise ~0, a shared 2-D field ~1)
"""
from __future__ import annotations
import numpy as np
from scipy.ndimage import median_filter, uniform_filter, gaussian_filter
from scipy.optimize import nnls

FLOOR = 1.0
GAUSS_TAIL99 = 2.0 * 2.3263 / 1.3490     # (q99 - q01) / IQR for a Gaussian
GAUSS_TAIL90 = 2.0 * 1.2816 / 1.3490


def _mad2(v):
    return (1.4826 * np.median(np.abs(v - np.median(v)))) ** 2


def _despike(ch):
    m = median_filter(ch, 3); r = ch - m
    s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-8
    out = ch.copy(); bad = np.abs(r) > 4 * s; out[bad] = m[bad]
    return out


def _haar(x):
    h, w = (x.shape[0] // 2) * 2, (x.shape[1] // 2) * 2; x = x[:h, :w]
    p00, p01, p10, p11 = x[0::2, 0::2], x[0::2, 1::2], x[1::2, 0::2], x[1::2, 1::2]
    return ((p00 + p01 + p10 + p11) / 2.0, (p00 + p01 - p10 - p11) / 2.0,
            (p00 - p01 + p10 - p11) / 2.0, (p00 - p01 - p10 + p11) / 2.0)


def _flat(a, keep=0.5):
    s = median_filter(a, 3)
    gx = np.zeros_like(s); gy = np.zeros_like(s)
    gx[:, 1:-1] = s[:, 2:] - s[:, :-2]; gy[1:-1] = s[2:] - s[:-2]
    e = uniform_filter(gx ** 2 + gy ** 2, 3)
    return e <= np.quantile(e, keep)


def _pyramid(chans, levels=3):
    """Per level: lists over channels of (approx, row, col, diag, flat mask)."""
    out = [[] for _ in range(levels)]
    for ch in chans:
        a = ch
        for k in range(levels):
            a, r, c, d = _haar(a); f = _flat(a)
            out[k].append((a, r, c, d, f))
    return out


def _band(pyr, k, j):
    return np.concatenate([t[j][t[4]] for t in pyr[k]])


def _lr(num, den):
    return float(np.log((num + FLOOR) / (den + FLOOR)))


def stats(img):
    x = np.asarray(img, float)
    raw = [x[..., c] for c in range(x.shape[-1])]
    chans = [_despike(c) for c in raw]
    pyr = _pyramid(chans)
    o = {}
    d1 = _band(pyr, 0, 3); v_d1 = _mad2(d1)
    # level
    o["log_sigma"] = float(np.log(v_d1 + FLOOR))
    votes = np.zeros(x.shape[:2], int); clip = np.zeros(x.shape[:2], bool)
    for ch in raw:
        m = median_filter(ch, 3); r = ch - m
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-8
        ext = (ch <= 2) | (ch >= 253)
        votes += ((np.abs(r) > 4 * s) & ext).astype(int); clip |= ext
    o["imp_frac"] = float(np.log10((votes >= 2).mean() + 1e-4))
    o["clip_frac"] = float(np.log10(clip.mean() + 1e-4))
    # marginal shape of the flat diagonal detail (raw channels, so impulses are not removed here)
    rawp = _pyramid(raw, 1); dr = _band(rawp, 0, 3)
    # +1 (8-bit unit) on both widths: a flat, nearly noiseless region has zero spread and the ratio
    # would be 0/0
    q = np.percentile(dr, [1, 10, 25, 75, 90, 99]); iqr = q[3] - q[2] + 1.0
    o["tail_99"] = float(np.log((q[5] - q[0] + 1.0) / iqr / GAUSS_TAIL99))
    o["tail_90"] = float(np.log((q[4] - q[1] + 1.0) / iqr / GAUSS_TAIL90))
    # signal dependence
    r_, m_ = [], []
    for t in pyr[0]:
        r_.append(t[3][t[4]]); m_.append(t[0][t[4]] / 2.0)
    r_ = np.concatenate(r_); m_ = np.concatenate(m_)
    edges = np.linspace(0, 255, 25); xs, ys, ws = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (m_ >= lo) & (m_ < hi)
        if s.sum() < 50: continue
        v = _mad2(r_[s]); c0 = 0.5 * (lo + hi)
        if c0 < np.sqrt(v) or 255 - c0 < np.sqrt(v): continue
        xs.append(c0); ys.append(v); ws.append(np.sqrt(s.sum()) / (v + FLOOR))
    if len(xs) >= 3:
        xs, ys, ws = map(np.asarray, (xs, ys, ws))
        (b, a1, c2), _ = nnls(np.stack([np.ones_like(xs), xs, xs ** 2], 1) * ws[:, None], ys * ws)
        v = b + a1 * 128 + c2 * 128 ** 2 + 1e-8
        o["nlf_lin"], o["nlf_quad"] = float(a1 * 128 / v), float(c2 * 128 ** 2 / v)
    else:
        o["nlf_lin"] = o["nlf_quad"] = 0.0
    # scale
    o["tilt_d2"] = _lr(_mad2(_band(pyr, 1, 3)), v_d1)
    o["tilt_d3"] = _lr(_mad2(_band(pyr, 2, 3)), v_d1)
    o["tilt_r3"] = _lr(_mad2(_band(pyr, 2, 1)), v_d1)
    o["tilt_c3"] = _lr(_mad2(_band(pyr, 2, 2)), v_d1)
    # direction
    o["row_exc"] = _lr(_mad2(_band(pyr, 0, 1)), v_d1)
    o["col_exc"] = _lr(_mad2(_band(pyr, 0, 2)), v_d1)
    o["dir3"] = _lr(_mad2(_band(pyr, 2, 1)), _mad2(_band(pyr, 2, 2)))
    # spectrum of the windowed residual (despiked channel minus a 5x5 median: keeps the noise and
    # removes most of the scene), averaged over channels
    H, W = chans[0].shape
    win = np.outer(np.hanning(H), np.hanning(W))
    psd = 0
    for ch in chans:
        res = ch - median_filter(ch, 5)
        F = np.fft.fftshift(np.fft.fft2((res - res.mean()) * win))
        psd = psd + np.abs(F) ** 2
    psd = psd / len(chans)
    fy = np.fft.fftshift(np.fft.fftfreq(H))[:, None]; fx = np.fft.fftshift(np.fft.fftfreq(W))[None, :]
    rad = np.sqrt(fx ** 2 + fy ** 2)
    bands = [(0.03125, 0.0625), (0.0625, 0.125), (0.125, 0.25), (0.25, 0.5)]
    pw = [psd[(rad >= lo) & (rad < hi)].mean() for lo, hi in bands]
    top = pw[-1] + 1e-8
    for k in range(4):
        o[f"rad{k + 1}"] = float(np.log(pw[k] / top + 1e-6)) if k < 3 else float(np.log(top + 1.0))
    valid = rad > 0.03125
    pv = psd[valid]; thr = np.quantile(pv, 0.99)
    o["ang_conc"] = float(pv[pv >= thr].sum() / pv.sum())
    cy, cx = H // 2, W // 2
    axis = np.r_[psd[cy, cx + 4:], psd[cy, :cx - 3], psd[cy + 4:, cx], psd[:cy - 3, cx]].mean()
    near = np.r_[psd[cy + 2, cx + 4:], psd[cy - 2, cx + 4:], psd[cy + 4:, cx + 2], psd[cy + 4:, cx - 2]].mean()
    o["axis_exc"] = float(np.log((axis + 1e-8) / (near + 1e-8)))
    rb = np.linspace(0.03125, 0.5, 31); prof = np.array([psd[(rad >= a) & (rad < b)].mean() for a, b in zip(rb[:-1], rb[1:])])
    lp = np.log(prof + 1e-8); smooth = np.polyval(np.polyfit(np.arange(len(lp)), lp, 2), np.arange(len(lp)))
    o["ring_peak"] = float((lp - smooth).max())
    # colour
    common = np.logical_and.reduce([t[4] for t in pyr[0]])            # same positions in every channel
    ds = [t[3][common] for t in pyr[0]]
    def _corr(u, v):
        su, sv = u.std(), v.std()
        return float(((u - u.mean()) * (v - v.mean())).mean() / (su * sv)) if su > 1e-6 and sv > 1e-6 else 0.0
    cc = [_corr(ds[i], ds[j]) for i in range(len(ds)) for j in range(i + 1, len(ds))]
    o["chan_corr"] = float(np.mean(cc)) if cc else 0.0
    return o


NAMES = list(stats(np.random.default_rng(0).normal(128, 20, (64, 64, 3))).keys())
