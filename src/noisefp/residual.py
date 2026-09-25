"""The residual-consistency arbiter: the descriptor that proposes also verifies.

Given a noisy query y and a candidate estimate x_hat, the residual r = y - x_hat is what the
candidate claims the noise was. If the candidate removed the right thing, r must carry the
signature of the noise the router IDENTIFIED - and that signature is computable exactly, because
calibration is offline: for a reference cell we know the generator, its parameters and its seed, so
the true noise field n = noisy - clean is available there and nowhere else is needed.

    score(x_hat) = || z(y - x_hat, x_hat) - mu_c ||_{sd_c}

where `c` is the calibration condition the router retrieved, and (mu_c, sd_c) are the mean and
per-coordinate spread of the same descriptor computed on the true noise fields of that condition's
reference cells. Lower is better. The scale in the denominator is not a convenience: it is how much
the descriptor of a CORRECT residual varies across content, so the distance is measured in units of
that variation.

Nothing here needs a clean image at query time and nothing is trained. The extra cost over having
the candidate's output is one descriptor evaluation - no additional denoiser call.

TWO DEVIATIONS FROM Z13 AS USED ON IMAGES, both forced by the input being a noise-like field rather
than a photograph, and both applied identically on the query and the reference side:

  offset      the field is evaluated at `field + 128` so the four-phase stage sees a flat scene
              plus the field, instead of a signal centred on zero.
  sig_slope   Z13 measures intensity dependence by binning the residual against the LOCAL MEAN of
              the same plane. On a noise field that local mean is flat and the coordinate
              degenerates. It is therefore recomputed by binning the field against the accompanying
              intensity image: the clean image on the reference side, the candidate's own estimate
              on the query side. That asymmetry is deliberate - x_hat is the only estimate of the
              scene available at query time - and it is what lets poisson and speckle be told apart
              from additive noise at all.
"""
from __future__ import annotations
import numpy as np

from .z13 import four_phase, _channels, _sig_vbins, _sig_slope
from .z17 import z17, REPRESENTATIONS, NAMES

IDX = REPRESENTATIONS["Z13"]
Z13_NAMES = [NAMES[i] for i in IDX]
SIG_POS = IDX.index(3)          # position of sig_slope inside the Z13 subset
OFFSET = 128.0
EPS = 1e-8

#: Weight of the leakage term. Mechanism consistency alone cannot see OVER-smoothing: a residual
#: that contains the noise AND some of the scene still resembles the noise. The leakage term closes
#: that, and on the operator pilot it removed exactly the two failures mechanism consistency had -
#: salt-and-pepper (median_5 chosen over median_3, 4.78 dB of regret -> 0.00) and correlated
#: Gaussian (wiener_5 over bilateral, 1.67 -> 0.00).
#:
#: THIS VALUE IS NOT SETTLED. It was read off a 20-cell pilot from {0, 0.5, 1, 2, 4}, which is far
#: too little to fix a hyperparameter. Fit it per fold on the TRAINING domains before any reported
#: number, exactly as `fixed` and `calibration-best` are fitted. Alone the term is worthless -
#: 46.5% pairwise accuracy, below chance - so it is a correction, never a criterion.
DEFAULT_LEAKAGE_WEIGHT = 1.0


def _intensity_slope(field, intensity):
    """Slope of log Var(field | intensity), binned against a SEPARATE intensity image."""
    r_flat, m_flat = [], []
    for cf, cg in zip(_channels(field), _channels(intensity)):
        rs, _ = four_phase(cf)
        _, ms = four_phase(cg)
        for r, m in zip(rs, ms):
            r_flat.append(r.ravel())
            m_flat.append(m.ravel())
    return _sig_slope(_sig_vbins(np.concatenate(r_flat), np.concatenate(m_flat)))


def leakage(field, intensity) -> float:
    """Correlation between the field's local energy and the edges of the accompanying image.

    A residual that is only noise is uncorrelated with the scene. A residual that also carries away
    detail concentrates where the edges are, so this rises. On the reference side it is computed on
    the true noise field against the clean image, where it is near zero by construction.
    """
    from scipy import ndimage as ndi
    g = ndi.gaussian_gradient_magnitude(np.asarray(intensity, dtype=np.float64).mean(-1), 1.0)
    e = ndi.gaussian_filter(np.abs(np.asarray(field, dtype=np.float64).mean(-1)), 1.0)
    g = g - g.mean()
    e = e - e.mean()
    return float((g * e).sum() / (np.sqrt((g * g).sum() * (e * e).sum()) + 1e-9))


def field_descriptor(field, intensity=None) -> np.ndarray:
    """Z13 of a noise-like field. `intensity` supplies the scene for the signal-dependence axis."""
    v = np.asarray(z17(np.asarray(field, dtype=np.float64) + OFFSET))[IDX].copy()
    if intensity is not None:
        v[SIG_POS] = _intensity_slope(field, intensity)
    return np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)


def reference_profile(descriptors, leaks=None) -> dict:
    """(mean, spread) of the descriptor - and of the leakage - over one condition's noise fields."""
    A = np.asarray(descriptors, dtype=np.float64)
    if A.ndim != 2 or len(A) < 2:
        raise ValueError("a reference profile needs at least two reference cells")
    sd = A.std(0)
    prof = {"mu": A.mean(0), "sd": np.where(sd < 1e-9, 1.0, sd), "n": len(A)}
    if leaks is not None:
        lk = np.asarray(leaks, dtype=np.float64)
        prof["leak_mu"] = float(lk.mean())
        prof["leak_sd"] = float(max(lk.std(), 1e-3))
    return prof


def build_reference_profiles(rows, conditions=None, exclude_domains=(), n_images=None,
                             half="calibration", progress=None):
    """{condition_id: profile} from regenerated calibration cells. No denoiser is executed.

    Only cells whose `image_half` is the calibration half are used, and whole content domains can
    be excluded so the profile of a fold never sees the domain it will be applied to.
    """
    from noisefp import b2v3_design as D
    want = set(conditions) if conditions is not None else None
    by_cond = {}
    for r in rows:
        if r["image_half"] != half:
            continue
        if r["domain_name"] in exclude_domains:
            continue
        if want is not None and r["condition_id"] not in want:
            continue
        by_cond.setdefault(r["condition_id"], []).append(r)

    out = {}
    for k, (cond, sub) in enumerate(sorted(by_cond.items())):
        sub = sorted(sub, key=lambda r: (r["domain_name"], r["image_id"]))
        if n_images is not None:
            per_dom = {}
            keep = []
            for r in sub:
                if per_dom.get(r["domain_name"], 0) < n_images:
                    keep.append(r)
                    per_dom[r["domain_name"]] = per_dom.get(r["domain_name"], 0) + 1
            sub = keep
        desc, leaks = [], []
        for r in sub:
            clean = D.load_clean(r["domain_name"], [r["image_id"]])[0]
            noisy = D.noisy_of(r, clean)
            desc.append(field_descriptor(noisy - clean, clean))
            leaks.append(leakage(noisy - clean, clean))
        out[cond] = reference_profile(desc, leaks)
        if progress is not None:
            progress(k + 1, len(by_cond), cond, out[cond]["n"])
    return out


def score(noisy, outputs, profile, leakage_weight=DEFAULT_LEAKAGE_WEIGHT) -> np.ndarray:
    """Distance of every candidate's residual to the condition's profile. Lower wins.

    Two terms, both in units of the spread the CORRECT residual shows across content:
      mechanism   standardized Euclidean distance of the residual's Z13 to the profile mean
      leakage     how far the residual's edge correlation is from the profile's
    """
    mu, sd = profile["mu"], profile["sd"]
    outs = np.asarray(outputs, dtype=np.float64)
    y = np.asarray(noisy, dtype=np.float64)
    if outs.ndim == y.ndim:
        outs = outs[None]
    d = np.empty(len(outs))
    for j, o in enumerate(outs):
        r = y - o
        v = field_descriptor(r, o)
        d[j] = np.sqrt((((v - mu) / sd) ** 2).sum())
        if leakage_weight and "leak_mu" in profile:
            d[j] += leakage_weight * abs(leakage(r, o) - profile["leak_mu"]) / profile["leak_sd"]
    return d


def arbitrate(noisy, out_a, out_b, profile, tol=0.0, leakage_weight=DEFAULT_LEAKAGE_WEIGHT):
    """Pairwise arbitration: True keeps `out_a`. Ties inside `tol` keep `out_b`, the anchor."""
    d = score(noisy, [out_a, out_b], profile, leakage_weight)
    return bool((d[1] - d[0]) > tol)
