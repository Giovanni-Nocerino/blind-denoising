"""Parametric suite v3 - the descriptor stage. CPU only, no denoiser is executed.

    python -m noisefp.b2v3_descriptors --out outputs/b2v3 --nproc 8

Regenerates all 18,000 noisy cells from their own parameters and seeds and computes the
17-coordinate superset once, cached to `<out>/z13.npz` keyed by row key. Z13 is the column subset
`z17.REPRESENTATIONS["Z13"]`; the superset is stored because it costs the same to compute and lets
the block ablation reuse these exact images later. Only Z13 enters any primary number.

Two integrity checks run before anything is written, because everything downstream rests on them:

  regeneration   a sample of cells is regenerated twice, independently, and the two noisy arrays
                 must be byte-identical. If they are not, the seeds do not pin the images and no
                 comparison in this suite means anything.
  bridge         `z17` recomputes the published X13 on the discrete benchmark. That certifies the
                 descriptor implementation against the frozen tensors rather than assuming it.
"""
from __future__ import annotations
import argparse, os, time

import numpy as np

from noisefp import b2v3_design as D

t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)


def _one_domain(args):
    """All cells of one content domain: 10 families x 6 levels x 30 photographs = 1,800."""
    domain, rows, out_dir = args
    from noisefp import b2v3_design as DD
    from noisefp.z17 import z17
    DD.register_conditions(DD.load_manifest(out_dir))
    by_image = {}
    for r in rows:
        by_image.setdefault(r["image_id"], []).append(r)
    keys, Z = [], []
    for image_id in sorted(by_image):
        clean = DD.load_clean(domain, [image_id])[0]
        for r in sorted(by_image[image_id], key=lambda x: (x["family"], x["level"])):
            keys.append(DD.row_key(r))
            Z.append(z17(DD.noisy_of(r, clean)))
    return domain, keys, np.asarray(Z, dtype=np.float64)


def check_regeneration(rows, n=24, seed=0):
    """A sampled cell regenerated twice must be byte-identical. Nothing downstream survives this
    failing, so it aborts rather than warns."""
    rng = np.random.default_rng(seed)
    pick = [rows[i] for i in rng.choice(len(rows), size=min(n, len(rows)), replace=False)]
    for r in pick:
        a = D.noisy_of(r)
        b = D.noisy_of(r)
        if not np.array_equal(a, b):
            raise RuntimeError(f"{D.row_key(r)}: two regenerations of the same cell differ; the "
                               "noise seed does not pin the image")
        if a.shape != (D.IMAGE_SIZE, D.IMAGE_SIZE, 3) or not np.isfinite(a).all():
            raise RuntimeError(f"{D.row_key(r)}: regenerated cell has shape {a.shape} or is not "
                               "finite")
        if float(a.min()) < 0.0 or float(a.max()) > 255.0:
            raise RuntimeError(f"{D.row_key(r)}: regenerated cell leaves [0, 255]")
    return len(pick)


def check_bridge():
    """`z17`'s first thirteen coordinates must reproduce the published X13."""
    from noisefp import bench
    from noisefp.z17 import z17
    rel, worst, ok = bench.check_bridge(z17)
    return rel, worst, ok


def main(argv=None):
    ap = argparse.ArgumentParser(description="Z13 descriptors for the parametric suite v3")
    ap.add_argument("--out", default="outputs/b2v3")
    ap.add_argument("--nproc", type=int, default=1)
    ap.add_argument("--sample", type=int, default=24, help="cells in the regeneration check")
    ap.add_argument("--skip-bridge", action="store_true",
                    help="skip the X13 bridge check; it needs the frozen discrete tensors")
    a = ap.parse_args(argv)

    from noisefp.z17 import REPRESENTATIONS, NAMES
    rows = D.load_manifest(a.out)
    D.register_conditions(rows)
    log(f"{len(rows)} cells in the frozen manifest")

    n = check_regeneration(rows, n=a.sample)
    log(f"regeneration check: {n} cells byte-identical across two independent regenerations")

    if not a.skip_bridge:
        rel, worst, ok = check_bridge()
        log(f"X13 bridge: worst relative deviation {worst:.2e}  ->  {'OK' if ok else 'FAIL'}")
        if not ok:
            for nm, v in zip(NAMES[:13], rel):
                log(f"    {nm:14s} {v:.2e}")
            raise RuntimeError("the descriptor does not reproduce the published X13; refusing to "
                               "write a tensor no published number can be joined to")

    path = os.path.join(a.out, "z13.npz")
    expected_keys = [D.row_key(r) for r in rows]
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        if list(z["keys"]) == expected_keys:
            log(f"cache hit {path} {z['Z'].shape}; nothing to do")
            return 0
        log("cached descriptor tensor does not match the frozen manifest; recomputing")

    by_domain = {}
    for r in rows:
        by_domain.setdefault(r["domain_name"], []).append(r)
    jobs = [(d, by_domain[d], a.out) for d in sorted(by_domain)]

    collected = {}
    if a.nproc > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(a.nproc) as pool:
            for domain, keys, Z in pool.imap_unordered(_one_domain, jobs):
                collected[domain] = (keys, Z)
                log(f"  domain {domain}  {Z.shape}")
    else:
        for j in jobs:
            domain, keys, Z = _one_domain(j)
            collected[domain] = (keys, Z)
            log(f"  domain {domain}  {Z.shape}")

    keys, blocks = [], []
    for domain in sorted(collected):
        k, Z = collected[domain]
        keys.extend(k)
        blocks.append(Z)
    Z = np.concatenate(blocks, axis=0)

    # Explicit key join with a cardinality assertion; never positional.
    if len(keys) != len(rows):
        raise RuntimeError(f"{len(keys)} descriptors for {len(rows)} manifest rows")
    if len(set(keys)) != len(keys):
        raise RuntimeError("descriptor keys are not unique")
    if set(keys) != set(expected_keys):
        raise RuntimeError("descriptor keys are not the manifest's row keys")
    if Z.shape != (len(rows), 17):
        raise RuntimeError(f"descriptor tensor has shape {Z.shape}, expected ({len(rows)}, 17)")
    if not np.isfinite(Z).all():
        raise RuntimeError("descriptor tensor contains non-finite values")

    pos = {k: i for i, k in enumerate(keys)}
    order = np.array([pos[k] for k in expected_keys])
    Z = Z[order]
    keys = expected_keys

    np.savez_compressed(path, keys=np.array(keys), Z=Z,
                        coordinate_names=np.array(NAMES),
                        z13_indices=np.array(REPRESENTATIONS["Z13"]),
                        protocol_hash=np.array(rows[0]["protocol_hash"]),
                        manifest_hash=np.array(D.manifest_hash(rows)))
    log(f"wrote {path}  Z{Z.shape}, Z13 = {len(REPRESENTATIONS['Z13'])} of 17 coordinates")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
