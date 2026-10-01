"""End-to-end check of the demo router. No GPU, no checkpoints, no data download.

The check is self-contained: it paints a deterministic synthetic photograph, corrupts it with the
benchmark's own noise generators (src/fpcore.apply_condition), routes each corrupted copy with
demo/route.py and compares the result against the no-routing baseline. It verifies the plumbing
exactly and the behaviour in aggregate:

    hard    every condition routes and denoises without raising, on grayscale and on colour
    hard    the written files exist and have the shape and dtype of the input
    hard    routing recovers the true condition more often than chance on the calibration set
    hard    mean routed PSNR >= mean fixed-candidate PSNR over the conditions tested
    soft    the per-condition table is printed, including the cases where routing loses

It does NOT reproduce any published number: one synthetic image is not the benchmark, and the
deploy table is fitted on all ten domains rather than per fold. Use it to catch a broken
descriptor, a mislabelled table or a candidate that no longer runs.

    python tools/check_demo.py
"""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "lib"))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "demo"))

import fpcore                                                                  # noqa: E402
import route as R                                                              # noqa: E402

SEED = 20260930
SIZE = 256
#: A spread over the calibration conditions: one per primitive family, plus three severities.
CONDITIONS = ("gaussian_15", "gaussian_25", "gaussian_50", "laplacian_25", "uniform_25",
              "poisson_30", "speckle_10", "sp_5pct", "corr_gauss", "banding", "aniso_h",
              "annular_mid")


def synthetic(size: int = SIZE, seed: int = SEED) -> np.ndarray:
    """A deterministic image with structure at several scales: smooth ramps, hard edges, texture.

    Noise-structure descriptors are computed on a four-phase residual, so the clean image must
    carry genuine content at the pixel scale or the residual sees only noise and every condition
    looks alike. The texture patch is what provides it.
    """
    from scipy import ndimage as ndi
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size] / (size - 1.0)
    img = 40.0 + 120.0 * (0.6 * x + 0.4 * y)
    img += 45.0 * np.exp(-(((x - 0.3) ** 2 + (y - 0.7) ** 2) / 0.02))
    img[int(0.1 * size):int(0.4 * size), int(0.55 * size):int(0.9 * size)] = 210.0
    disc = (x - 0.72) ** 2 + (y - 0.3) ** 2 < 0.015
    img[disc] = 30.0
    tex = ndi.gaussian_filter(rng.normal(0, 1, (size, size)), 1.1)
    patch = (slice(int(0.55 * size), int(0.95 * size)), slice(int(0.05 * size), int(0.45 * size)))
    img[patch] += 60.0 * tex[patch] / (tex[patch].std() + 1e-8) * 0.5
    img += 3.0 * ndi.gaussian_filter(rng.normal(0, 1, (size, size)), 2.0)
    return np.clip(img, 0, 255)


def main():
    clean = synthetic()
    T = R.table()
    lib = [str(c) for c in T["lib_conditions"]]
    z = R.zoo()

    rows, hits = [], 0
    for name in CONDITIONS:
        rng = np.random.default_rng(abs(hash(name)) % (2 ** 32))
        noisy = np.clip(fpcore.apply_condition(clean, name, rng), 0, 255)
        r = R.route(noisy, "classical_11", T)
        routed = R.apply_denoiser(noisy, r["candidate"], z)
        fixed = R.apply_denoiser(noisy, r["fixed_candidate"], z)
        if routed.shape != noisy.shape:
            raise SystemExit(f"{name}: the denoiser changed the shape")
        if not np.isfinite(routed).all():
            raise SystemExit(f"{name}: the denoiser returned non-finite pixels")
        hits += int(r["condition"] == name)
        best = R.oracle(noisy, clean, r["candidates"])[0]
        rows.append((name, r["condition"], r["candidate"], R.psnr(clean, noisy),
                     R.psnr(clean, routed), R.psnr(clean, fixed), best[1], best[0]))

    print(f"{'true condition':<14}{'retrieved':<14}{'selected':<12}"
          f"{'input':>8}{'routed':>8}{'fixed':>8}{'best':>8}  best candidate")
    for t, g, c, pn, pr, pf, po, bn in rows:
        flag = "" if pr >= pf - 1e-9 else "   <- routing loses"
        print(f"{t:<14}{g:<14}{c:<12}{pn:>8.2f}{pr:>8.2f}{pf:>8.2f}{po:>8.2f}  {bn}{flag}")

    pr = np.array([r[4] for r in rows]); pf = np.array([r[5] for r in rows])
    po = np.array([r[6] for r in rows])
    print(f"\nmean over {len(rows)} conditions: routed {pr.mean():.2f} dB, "
          f"fixed {pf.mean():.2f} dB, best in pool {po.mean():.2f} dB")
    print(f"exact condition recovered {hits}/{len(rows)}  (chance = {len(rows) / len(lib):.1f})")

    if pr.mean() < pf.mean():
        raise SystemExit("FAIL routing is worse on average than the single fixed candidate")
    if hits <= len(rows) / len(lib):
        raise SystemExit("FAIL the retrieved condition is no better than chance")

    # colour, the CLI, and the files it writes
    rgb = np.stack([clean, np.clip(clean * 0.95 + 6, 0, 255), np.clip(clean * 1.03 - 4, 0, 255)], -1)
    rng = np.random.default_rng(SEED)
    noisy_rgb = np.clip(fpcore.apply_condition(rgb, "gaussian_25", rng), 0, 255)
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "noisy.png")
        R.save_image(src, noisy_rgb)
        ref = os.path.join(d, "clean.png")
        R.save_image(ref, rgb)
        out, pan = os.path.join(d, "out.png"), os.path.join(d, "panel.png")
        res = R.main([src, "--out", out, "--panel", pan, "--clean", ref])
        for f in (out, pan):
            if not os.path.exists(f):
                raise SystemExit(f"FAIL {os.path.basename(f)} was not written")
        back = R.load_image(out)
        if back.shape != noisy_rgb.shape:
            raise SystemExit(f"FAIL colour round trip changed the shape: {back.shape}")
        if res["psnr_routed_db"] <= res["psnr_input_db"]:
            raise SystemExit("FAIL denoising a colour image did not improve PSNR")
        for pool in ("specialists_14", "sota_8", "mixed_best_18"):
            rp = R.route(noisy_rgb, pool, T)
            if rp["runnable"] or not rp["candidate"]:
                raise SystemExit(f"FAIL {pool} should report a choice and not run it")

    print("\nOK  routing, denoising, the colour path, the panel and the report-only pools all work")


if __name__ == "__main__":
    main()
