"""Shot noise plus read noise on every pixel: Poisson-Gaussian conditions, classical pool.

    python tools/poisson_gaussian_conditions.py --generate --imagenette <root> [--workers N]
    python tools/poisson_gaussian_conditions.py --analyze

POST-FREEZE ANALYSIS, declared as such. Written on 6 November 2026 after the ICLR 2027 reviews
(reviewer eBVG, weakness 2, and reviewer q5fo: noise outside the designed space), with the same
design as tools/jpeg_conditions.py, whose reproduction gate, image loading, scoring and analysis it
reuses. The frozen benchmark and its 14 calibration conditions are not touched; the new cells are
held-out queries only.

Why it is new: the benchmark's G25+P30 mixtures are spatial pixel masks (each pixel carries
either Gaussian or Poisson noise), so no frozen condition has both on the same pixel, which is the
standard model of a camera sensor.

THE CONDITIONS, fixed before the first image was generated:

    shot noise   poisson_30 and poisson_10 (two calibration conditions), drawn with the frozen seed
                 of that base cell, seed_of(domain, base condition, image) from src/run_all.py, so
                 the shot realisation is the one already in the benchmark (and, like it, clipped
                 to [0, 255] by rgbnoise.apply_rgb)
    read noise   additive Gaussian, independent per channel, sigma_read in {5, 15, 25}, drawn from
                 numpy.random.default_rng([seed_of(...), 20261106, sigma_read]); the sum is
                 clipped to [0, 255] once more
    names        <base>+read<sigma_read>, six conditions

At mid-grey the shot standard deviation is about 33 (poisson_30) and 57 (poisson_10) grey levels,
so read noise of 5 is a small perturbation and 25 a substantial one.

Images, candidates, descriptor and analysis are exactly those of tools/jpeg_conditions.py.

Writes experiments/poisson_gaussian/pg_classical.npz (generate) and csv/poisson_gaussian_conditions.csv
(analyze, with the matching tables/poisson_gaussian_conditions.tex).
"""
from __future__ import annotations

import argparse, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jpeg_conditions as J                                    # sets the working directory and paths

import loaders as L
import d13_final

BASES = ("poisson_30", "poisson_10")
READ = (5, 15, 25)
CONDITIONS = [(b, s) for b in BASES for s in READ]
NAMES = [f"{b}+read{s}" for b, s in CONDITIONS]
READ_STREAM = 20261106
OUT = os.path.join(J.FINAL, "experiments", "poisson_gaussian", "pg_classical.npz")


def corrupt(im, di, ci, ii, s):
    """One declared cell: the frozen shot-noise draw of (domain di, base condition ci, image ii),
    plus read noise sigma s. The single definition used by generation and by the GPU scoring."""
    import rgbnoise, fpcore as F
    seed = J.seed_of(di, ci, ii)
    y = rgbnoise.apply_rgb(im, F.COND_NAMES[ci], np.random.default_rng(seed))
    return np.clip(y + np.random.default_rng([seed, READ_STREAM, s]).normal(0.0, s, y.shape), 0, 255)


def _work(job):
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    di, root, d, conds = job
    zoo = J._zoo(); names = list(zoo)
    imgs = J.load_domain(root, d)
    P = np.empty((len(CONDITIONS), J.N_IMG, len(names))); Z = np.empty((len(CONDITIONS), J.N_IMG, 17))
    for k, (base, s) in enumerate(CONDITIONS):
        ci = conds.index(base)
        for ii, im in enumerate(imgs):
            y = corrupt(im, di, ci, ii, s)
            Z[k, ii] = d13_final.z17(y)
            P[k, ii] = [J.psnr(im, np.stack([zoo[n](y[..., c]) for c in range(3)], -1)) for n in names]
    return di, P, Z


def generate(root, workers):
    import multiprocessing as mp
    D = L.load_discrete()
    names = J.gate(root, D)
    nd = len(D["domains"])
    P = np.empty((nd, len(CONDITIONS), J.N_IMG, len(names))); Z = np.empty((nd, len(CONDITIONS), J.N_IMG, 17))
    jobs = [(di, root, d, list(D["conds"])) for di, d in enumerate(D["domains"])]
    with mp.Pool(workers) as pool:
        for di, p, z in pool.imap_unordered(_work, jobs):
            P[di], Z[di] = p, z
            J.log(f"domain {D['domains'][di]} done")
    if not (np.isfinite(P).all() and np.isfinite(Z).all()):
        raise RuntimeError("non-finite values in the generated tensors")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(OUT, P=P, Z17=Z, names=np.array(names), conditions=np.array(NAMES),
                        domains=np.array(D["domains"]), read_sigma=np.array([s for _, s in CONDITIONS]),
                        bases=np.array([b for b, _ in CONDITIONS]))
    J.log(f"wrote {os.path.relpath(OUT, J.FINAL)}  P {P.shape}  Z17 {Z.shape}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--imagenette", help="root holding the ten ImageNette domain folders")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    if a.generate:
        if not a.imagenette:
            ap.error("--generate needs --imagenette")
        generate(a.imagenette, a.workers)
    if a.analyze:
        J.analyze(out_npz=OUT, names=NAMES, conditions=CONDITIONS,
                  csv_name="poisson_gaussian_conditions", param="read_sigma")
