"""Stage B - the reference bank: descriptor and leakage of every TRUE noise field. CPU, no denoiser.

    python -m noisefp.b2v3_arbiter_reference --out outputs/b2v3 --nproc 8

For every calibration-half cell of every condition and every content domain - 60 x 10 x 15 = 9,000 -
regenerate the noisy image from the manifest's own parameters and seed, take `n = noisy - clean`,
and record `z(n, clean)` and `leak(n, clean)`.

PER CELL, NEVER AGGREGATED. The analysis needs profiles, but a profile is a mean and a spread over
some SET of cells, and which set depends on the neighbourhood size, the pooling rule and the fold -
none of which should be frozen into a cached file. Storing the 9,000 rows leaves every one of those
choices open forever at the cost of 9,000 x 14 float64, under a megabyte.

Resumable per domain. Re-running validates the cache against the manifest hash and does nothing.
"""
from __future__ import annotations
import argparse, os, time

import numpy as np

from noisefp import b2v3_design as D
from noisefp import residual as R

t0 = time.time()


def log(m):
    print(f"[{time.time() - t0:7.1f}s] {m}", flush=True)


def _one_domain(args):
    domain, out_dir = args
    from noisefp import b2v3_design as DD
    from noisefp import residual as RR
    rows = DD.load_manifest(out_dir)
    DD.register_conditions(rows)
    sub = [r for r in rows if r["domain_name"] == domain and r["image_half"] == "calibration"]
    sub.sort(key=lambda r: (r["condition_id"], r["image_id"]))
    by_image = {}
    for r in sub:
        by_image.setdefault(r["image_id"], []).append(r)
    keys, desc, leak = [], [], []
    for image_id in sorted(by_image):
        clean = DD.load_clean(domain, [image_id])[0]
        for r in by_image[image_id]:
            n = DD.noisy_of(r, clean) - clean
            keys.append(DD.row_key(r))
            desc.append(RR.field_descriptor(n, clean))
            leak.append(RR.leakage(n, clean))
    return domain, keys, np.asarray(desc, float), np.asarray(leak, float)


def main(argv=None):
    ap = argparse.ArgumentParser(description="reference bank of true-noise-field descriptors")
    ap.add_argument("--out", default="outputs/b2v3")
    ap.add_argument("--nproc", type=int, default=1)
    a = ap.parse_args(argv)

    arb = os.path.join(a.out, "arbiter")
    os.makedirs(os.path.join(arb, "reference_shards"), exist_ok=True)
    rows = D.load_manifest(a.out)
    mhash = D.manifest_hash(rows)
    domains = sorted({r["domain_name"] for r in rows})
    expected = [D.row_key(r) for r in rows if r["image_half"] == "calibration"]
    log(f"{len(expected)} calibration-half cells over {len(domains)} domains")

    final = os.path.join(arb, "reference_descriptors.npz")
    if os.path.exists(final):
        z = np.load(final, allow_pickle=True)
        if str(z["manifest_hash"]) == mhash and sorted(z["keys"].tolist()) == sorted(expected):
            log(f"cache hit {final}; nothing to do")
            return 0
        log("existing reference bank does not match this manifest; rebuilding")

    todo = [d for d in domains
            if not os.path.exists(os.path.join(arb, "reference_shards", f"{d}.npz"))]
    log(f"{len(domains) - len(todo)} domains already done, {len(todo)} to run")

    def save(domain, keys, desc, leak):
        p = os.path.join(arb, "reference_shards", f"{domain}.npz")
        np.savez_compressed(p + ".tmp.npz", keys=np.array(keys), desc=desc, leak=leak,
                            manifest_hash=np.array(mhash))
        os.replace(p + ".tmp.npz", p)

    if a.nproc > 1 and todo:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(a.nproc) as pool:
            for d, k, de, lk in pool.imap_unordered(_one_domain, [(d, a.out) for d in todo]):
                save(d, k, de, lk)
                log(f"  {d}  {de.shape}")
    else:
        for d in todo:
            _, k, de, lk = _one_domain((d, a.out))
            save(d, k, de, lk)
            log(f"  {d}  {de.shape}")

    keys, desc, leak = [], [], []
    for d in domains:
        z = np.load(os.path.join(arb, "reference_shards", f"{d}.npz"), allow_pickle=True)
        if str(z["manifest_hash"]) != mhash:
            raise RuntimeError(f"shard {d} was built against a different manifest")
        keys.extend(z["keys"].tolist()); desc.append(z["desc"]); leak.append(z["leak"])
    desc = np.concatenate(desc); leak = np.concatenate(leak)

    if sorted(keys) != sorted(expected):
        raise RuntimeError(f"{len(keys)} reference rows, expected {len(expected)}")
    if len(set(keys)) != len(keys):
        raise RuntimeError("duplicate reference keys")
    if not np.isfinite(desc).all() or not np.isfinite(leak).all():
        raise RuntimeError("non-finite values in the reference bank")
    order = np.array([keys.index(k) for k in expected]) if False else None
    pos = {k: i for i, k in enumerate(keys)}
    order = np.array([pos[k] for k in expected])

    np.savez_compressed(final, keys=np.array(expected), desc=desc[order], leak=leak[order],
                        manifest_hash=np.array(mhash),
                        coordinate_names=np.array(R.Z13_NAMES))
    log(f"wrote {final}  desc{desc.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
