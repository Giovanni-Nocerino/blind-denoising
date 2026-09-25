#!/usr/bin/env python3
"""Why MC-SURE fails on this benchmark. Three falsifiable checks, CPU, seconds.

    python tools/sure_clipping_check.py

1. The Monte-Carlo divergence against a case with a closed form. For a linear shift-invariant
   filter with periodic boundaries the Jacobian is the convolution matrix, so trace/N is exactly the
   centre tap of the kernel.
2. SURE against the true MSE on UNCLIPPED data, where Stein's identity holds exactly.
3. The same with the image clipped to [0,255] - which is what `fpcore.corrupt` does to every
   condition in the benchmark (`np.clip(..., 0, 255)`), because the images are 8-bit.

The conclusion the paper can state: the estimator is right and the assumption is not. Clipping is
not a detail of our generator, it is what an 8-bit photograph is, so the failure is the one a
practitioner would meet.
"""
import numpy as np
from scipy.ndimage import gaussian_filter

SIGMA, BLUR, EPS = 35.0, 1.2, 1.0


def blur(y, s=BLUR):
    return np.stack([gaussian_filter(im, (s, s, 0), mode="wrap") for im in np.asarray(y, float)])


def mc_divergence(apply, noisy, denoised, eps=EPS, seed=1):
    b = np.random.default_rng(seed).standard_normal(noisy.shape)
    pert = apply(noisy + eps * b)
    return np.array([float((b[i] * (pert[i] - denoised[i])).sum()) / eps for i in range(len(noisy))])


def sure(noisy, denoised, div, sigma):
    N = noisy[0].size
    return np.array([((denoised[i] - noisy[i]) ** 2).sum() / N - sigma ** 2
                     + 2 * sigma ** 2 * div[i] / N for i in range(len(noisy))])


def main(n=8, size=256, seed=7):
    rng = np.random.default_rng(seed)
    x = np.clip(rng.normal(128, 60, (n, size, size, 3)), 0, 255)

    print("1. Monte-Carlo divergence against the analytic trace")
    for s in (0.8, 1.6):
        delta = np.zeros((1, 64, 64, 3)); delta[0, 32, 32, :] = 1.0
        centre = float(gaussian_filter(delta[0], (s, s, 0), mode="wrap")[32, 32, 0])
        y = x + SIGMA * rng.normal(size=x.shape)
        got = mc_divergence(lambda v, q=s: blur(v, q), y, blur(y, s)) / y[0].size
        ok = abs(got.mean() - centre) < 0.02 * centre
        print(f"   blur {s}: analytic {centre:.6f}  MC {got.mean():.6f}  [{'OK' if ok else 'MISMATCH'}]")

    print("\n2-3. SURE against the true MSE")
    for label, clip in (("unclipped  y = x + sigma*eps", False),
                        ("clipped    y = clip(x + sigma*eps, 0, 255)", True)):
        y = x + SIGMA * rng.normal(size=x.shape)
        if clip:
            y = np.clip(y, 0, 255)
        d = blur(y)
        div = mc_divergence(blur, y, d)
        true_mse = np.mean([((d[i] - x[i]) ** 2).mean() for i in range(n)])
        realised = float(np.mean([(y[i] - x[i]).std() for i in range(n)]))
        s_nom = sure(y, d, div, SIGMA).mean()
        s_eff = sure(y, d, div, realised).mean()
        print(f"   {label}")
        print(f"      realised noise std {realised:6.2f} (nominal {SIGMA})")
        print(f"      true MSE {true_mse:8.2f}   SURE(nominal) {s_nom:8.2f} "
              f"({100 * (s_nom / true_mse - 1):+5.1f}%)   SURE(realised) {s_eff:8.2f} "
              f"({100 * (s_eff / true_mse - 1):+5.1f}%)")
    print("\nStein's identity needs y = x + sigma*eps with eps Gaussian and unbounded. Clipping "
          "breaks it,\nand the bias depends on div(f), so it moves candidates by different "
          "amounts - it distorts\nthe ranking, not just the level. That is what the selection arm "
          "pays for.")


if __name__ == "__main__":
    main()
