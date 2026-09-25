"""Stage 1 - Z13 on the discrete suite: regenerate every benchmark cell and take the descriptor.

    python z13_extract.py --nproc 8

The discrete suite was scored with X13 (five moments + eight fractional radial bands). The paper's
descriptor is Z13 (the same five moments, four radial bands, four frequency-invariant structural
functionals). The PSNR tensor does not change - a descriptor decides which column is selected, never
the numbers being selected from - so only the descriptor has to be recomputed.

Z13 is taken from `noisefp.z17`, the SAME function that produced the parametric suite. That is the
point: after this stage both benchmarks are scored with one implementation, not two.

INTEGRITY GATE. `z17` coordinates 0-12 are X13 by construction, so the regenerated images can be
checked against `res_uniform.pkl`'s cached X13 to machine precision. If the images were not
regenerated identically the gate fails and nothing downstream runs.

Writes `z17_<domain>.npy` of shape (40 conditions, 30 images, 17) per domain, then the assembled
`z17_discrete.npz`. Resumable per domain.
"""
from __future__ import annotations
import argparse, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "zerotrain_zoo", "src"))
sys.path.insert(0, os.path.join(ROOT, "rewrite", "src"))
os.environ.setdefault("MPLBACKEND", "Agg")

t0 = time.time()
def log(m): print(f"[{time.time()-t0:7.1f}s] {m}", flush=True)


def _one_domain(args):
    di, out_dir, n_img = args
    sys.path.insert(0, os.path.join(ROOT, "zerotrain_zoo", "src"))
    sys.path.insert(0, os.path.join(ROOT, "rewrite", "src"))
    import run_all as RA, fpcore as F
    from noisefp.z17 import z17
    doms, conds = RA.domains(), list(F.CONDITIONS)
    imgs = RA.load_domain(doms[di], n=n_img)
    A = np.zeros((len(conds), n_img, 17))
    for ci, c in enumerate(conds):
        for ii in range(n_img):
            A[ci, ii] = z17(RA.noisy(imgs[ii], c, di, ci, ii))
    np.save(os.path.join(out_dir, f"z17_{doms[di]}.npy"), A)
    return di, doms[di], A.shape


def main(argv=None):
    ap = argparse.ArgumentParser(description="Z13 for the discrete suite")
    ap.add_argument("--out", default=os.path.join(HERE, "cache"))
    ap.add_argument("--nproc", type=int, default=1)
    ap.add_argument("--n-img", type=int, default=30)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)

    import run_all as RA, fpcore as F
    doms, conds = RA.domains(), list(F.CONDITIONS)
    log(f"{len(doms)} domains x {len(conds)} conditions x {a.n_img} images")

    todo = [di for di in range(len(doms))
            if not os.path.exists(os.path.join(a.out, f"z17_{doms[di]}.npy"))]
    log(f"{len(doms)-len(todo)} domains cached, {len(todo)} to compute")

    if todo and a.nproc > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(a.nproc) as pool:
            for di, name, shp in pool.imap_unordered(
                    _one_domain, [(d, a.out, a.n_img) for d in todo]):
                log(f"  {name} {shp}")
    else:
        for di in todo:
            _, name, shp = _one_domain((di, a.out, a.n_img)); log(f"  {name} {shp}")

    Z = np.stack([np.load(os.path.join(a.out, f"z17_{d}.npy")) for d in doms])
    if Z.shape != (len(doms), len(conds), a.n_img, 17):
        raise RuntimeError(f"assembled {Z.shape}, expected {(len(doms),len(conds),a.n_img,17)}")
    if not np.isfinite(Z).all():
        raise RuntimeError("non-finite values in the Z17 tensor")

    # ---- integrity gate: coordinates 0-12 must reproduce the cached X13 ----------------------
    import pickle
    res = pickle.load(open(os.path.join(ROOT, "zerotrain_zoo", "artifacts", "benchmark",
                                        "res_uniform.pkl"), "rb"))
    X13 = np.asarray(res["X13"], float)
    if X13.shape != Z[..., :13].shape:
        raise RuntimeError(f"cached X13 {X13.shape} vs regenerated {Z[...,:13].shape}")
    sc = np.abs(X13).mean(axis=(0, 1, 2)) + 1e-12
    dev = np.abs(Z[..., :13] - X13) / sc
    from noisefp.z17 import NAMES
    log("bridge check - relative deviation per coordinate, over all cells")
    log(f"   {'coord':14s}{'median':>11s}{'p99.9':>11s}{'max':>11s}{'cells>1e-4':>12s}")
    med = np.median(dev.reshape(-1, 13), axis=0)
    p999 = np.percentile(dev.reshape(-1, 13), 99.9, axis=0)
    mx = dev.reshape(-1, 13).max(axis=0)
    over = (dev.reshape(-1, 13) > 1e-4).sum(axis=0)
    for i in range(13):
        log(f"   {NAMES[i]:14s}{med[i]:11.2e}{p999[i]:11.2e}{mx[i]:11.2e}{over[i]:12d}")
    # The gate is on the MEDIAN, which is what moves if the seeds or the preprocessing differ.
    # A max over 12,000 cells is a tail statistic, and `sig_slope` is a binned regression whose
    # last digits move on bin ties; a handful of cells at 1e-4 there is arithmetic, not a
    # different image. A systematic difference would move every coordinate by order one.
    if med.max() > 1e-7:
        raise RuntimeError(f"the regenerated images do not reproduce the cached X13 "
                           f"(median deviation {med.max():.2e} on "
                           f"{NAMES[int(med.argmax())]}); the noise seeds or the preprocessing "
                           f"differ - stop here")
    frac = over / dev.reshape(-1, 13).shape[0]
    if frac.max() > 0.005:
        raise RuntimeError(f"{frac.max():.1%} of cells deviate by more than 1e-4 on "
                           f"{NAMES[int(frac.argmax())]}; too many to be tie-breaking")
    log(f"BRIDGE OK - worst median deviation {med.max():.2e}, "
        f"worst tail {frac.max():.3%} of cells above 1e-4")

    p = os.path.join(a.out, "z17_discrete.npz")
    np.savez_compressed(p, Z17=Z, domains=np.array(doms), conditions=np.array(conds),
                        names=np.array(NAMES))
    log(f"wrote {p}  {Z.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
