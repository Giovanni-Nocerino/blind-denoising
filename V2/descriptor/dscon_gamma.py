#!/usr/bin/env python3
"""dscon + gamma: the descriptor of the journal version, routed with 5-NN. FROZEN 2 December 2026
(Giovanni's decision); replaces dscon 1-NN (dscon.py, frozen 30 November 2026, kept unchanged).

    descriptor(img) -> np.ndarray of 8 values; NAMES lists them.
    route(D2, li, Lmean) -> chosen candidate per query (k-NN over calibration references).

img: H x W x 3 float array on [0, 255]. CPU, deterministic, no training.

The first 7 values are dscon (see dscon.py). The 8th is

  gamma   exponent of the noise-level function, var(noise) ~ intensity^gamma: 0 additive, 1 Poisson,
          2 speckle. Residual: 2x2 Haar diagonal detail r = (p00 - p01 - p10 + p11) / 2 (variance sigma^2
          for white noise; cancels constant and linear intensity). Only the flatter half of the 2x2 block
          positions is used (lowest local gradient of the 3x3-median-filtered block means). Robust
          variance (MAD^2) of r in 10 bins of log block-mean on the absolute scale [4, 251]; bins with
          fewer than 50 samples, or whose centre is within one robust sd of 0 or 255 (clipping), are
          dropped; gamma is the weighted slope of log variance on log intensity (weights sqrt(count)).
          Fewer than 3 usable bins -> 0. Channels are pooled.

Router: the references are standardized with the reference mean and sd; each reference label maps to the
vector of mean PSNRs of the candidates over that label's references; a query takes the mean of those
vectors over its K = 5 nearest references and picks the argmax (K = 1 is the conference router).
"""
from __future__ import annotations
import numpy as np
from scipy.ndimage import median_filter, uniform_filter

import dscon

NAMES = list(dscon.NAMES) + ["gamma"]
K = 5

_GUARD = 1.0
_LOG_EDGES = np.linspace(np.log(4.0), np.log(251.0), 11)


def _haar(ch):
    x = np.asarray(ch, float); h, w = (x.shape[0] // 2) * 2, (x.shape[1] // 2) * 2; x = x[:h, :w]
    p00, p01, p10, p11 = x[0::2, 0::2], x[0::2, 1::2], x[1::2, 0::2], x[1::2, 1::2]
    return (p00 - p01 - p10 + p11) / 2.0, (p00 + p01 + p10 + p11) / 4.0


def _flat(m, keep=0.5):
    s = median_filter(m, 3)
    gx = np.zeros_like(s); gy = np.zeros_like(s)
    gx[:, 1:-1] = s[:, 2:] - s[:, :-2]; gy[1:-1] = s[2:] - s[:-2]
    e = uniform_filter(gx ** 2 + gy ** 2, 3)
    return e <= np.quantile(e, keep)


def _mad2(v):
    return (1.4826 * np.median(np.abs(v - np.median(v)))) ** 2


def gamma(img) -> float:
    a = np.asarray(img, float); chans = [a] if a.ndim == 2 else [a[..., c] for c in range(a.shape[-1])]
    R, M = [], []
    for ch in chans:
        r, m = _haar(ch); f = _flat(m); R.append(r[f]); M.append(m[f])
    r = np.concatenate(R); m = np.concatenate(M)
    idx = np.digitize(np.log(np.clip(m, 1e-3, None)), _LOG_EDGES) - 1
    xs, ys, ws = [], [], []
    for b in range(len(_LOG_EDGES) - 1):
        s = idx == b
        if s.sum() < 50:
            continue
        v = _mad2(r[s]); c = np.exp((_LOG_EDGES[b] + _LOG_EDGES[b + 1]) / 2)
        if v <= 0 or c < _GUARD * np.sqrt(v) or 255 - c < _GUARD * np.sqrt(v):
            continue
        xs.append(np.log(c)); ys.append(np.log(v)); ws.append(np.sqrt(s.sum()))
    if len(xs) < 3:
        return 0.0
    return float(np.polyfit(xs, ys, 1, w=ws)[0])


def descriptor(img) -> np.ndarray:
    return np.append(dscon.descriptor(img), gamma(img))


def route(D2, li, Lmean, k=K):
    """D2: squared standardized distances (queries x references); li: label index of each reference;
    Lmean: labels x candidates mean PSNR. Returns the chosen candidate index per query."""
    if k == 1:
        return Lmean[li[D2.argmin(1)]].argmax(1)
    nk = np.argpartition(D2, k - 1, 1)[:, :k]
    return Lmean[li[nk]].mean(1).argmax(1)
