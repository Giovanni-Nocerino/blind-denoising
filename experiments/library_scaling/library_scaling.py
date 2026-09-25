#!/usr/bin/env python3
"""Does the router improve when the calibration library grows, as Liu's CNN did with more data?

    python specialists_v2/library_scaling.py descriptors --workers 8     # CPU, ~30 min, resumable
    python specialists_v2/library_scaling.py analyze                     # seconds

The symmetric answer to "you gave the CNN nine times the images". The CNN used 19,440 LABELLED
training examples to fit weights; the router fits nothing, it retrieves against a library of
references. So the matching experiment is not more compute, it is more references: photographs at
sorted positions 90-329 - the block the Liu package reserves for extra training images, disjoint
from the discrete suite (0-29), the parametric suite (30-59) and the fresh-photograph test (60-89).

No denoiser ever runs on these photographs, and no PSNR is needed for them: a reference contributes
its descriptor and its condition label, nothing else. The condition -> best-candidate table stays
exactly as frozen, estimated from the original cells. Hence no GPU.

What changes and what does not:
    references   the 14 calibration conditions on n in {30, 60, 120, 270} photographs per training
                 domain; standardisation is refitted on whatever references the arm uses
    queries      unchanged - the 26 held-out conditions on the 30 benchmark photographs of the
                 held-out domain
    PSNR         unchanged - the frozen tensor
So the arms are paired cell by cell, and the only moving part is how much evidence the retrieval
step has about what each calibration condition looks like.

Declared secondary: library size is part of the frozen protocol, so this is reported as a scaling
analysis beside the frozen n = 30, never in place of it.
"""
from __future__ import annotations
import argparse, os, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (ROOT / "discrete_z13", ROOT / "zerotrain_zoo" / "src", ROOT / "rewrite" / "src", HERE):
    sys.path.insert(0, str(p))

EXTRA_START, EXTRA_COUNT = 90, 240          # the same block the Liu package uses
SIZES = (30, 60, 120, 270)
CACHE = HERE / "results" / "library"


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def load_positions(domain, start, count):
    """Photographs at sorted positions [start, start+count), loaded exactly as run_all does."""
    from PIL import Image
    import run_all
    p = os.path.join(run_all.ROOT, domain, "val")
    if not os.path.isdir(p):
        p = os.path.join(run_all.ROOT, domain)
    files = sorted(os.listdir(p))[start:start + count]
    if len(files) != count:
        raise SystemExit(f"{domain}: only {len(files)} photographs from position {start}")
    out = []
    for f in files:
        a = np.asarray(Image.open(os.path.join(p, f)).convert("RGB"), dtype=np.float64)
        h, w = a.shape[:2]
        i, j = (h - run_all.SIZE) // 2, (w - run_all.SIZE) // 2
        out.append(a[i:i + run_all.SIZE, j:j + run_all.SIZE])
    return np.stack(out)


def _work(job):
    """One (domain, condition): descriptors of 240 fresh photographs under that condition."""
    di, domain, ci, cond = job
    import run_all
    from noisefp.z17 import z17
    imgs = load_positions(domain, EXTRA_START, EXTRA_COUNT)
    Z = np.empty((len(imgs), 17))
    for k in range(len(imgs)):
        ii = EXTRA_START + k                       # global index -> a seed disjoint from everything
        Z[k] = z17(run_all.noisy(imgs[k], cond, di, ci, ii))
    return di, ci, Z


def stage_descriptors(args):
    import fpcore as F, run_all
    if os.environ.get("IMAGENETTE_ROOT"):
        run_all.ROOT = os.path.expanduser(os.environ["IMAGENETTE_ROOT"])
    doms = run_all.domains()
    lib = list(F.LIB_NAMES)
    CACHE.mkdir(parents=True, exist_ok=True)
    todo = []
    for di, d in enumerate(doms):
        if (CACHE / f"refs_{d}.npz").exists():
            log(f"  {d}: cached"); continue
        todo += [(di, d, ci, c) for ci, c in enumerate(lib)]
    if not todo:
        log("all domains cached"); return
    log(f"{len(todo)} (domain, condition) jobs x {EXTRA_COUNT} photographs on {args.workers} cores")
    import multiprocessing as mp
    acc = {}
    t0 = time.time()
    with mp.get_context("fork").Pool(args.workers) as pool:
        for n, (di, ci, Z) in enumerate(pool.imap_unordered(_work, todo), 1):
            acc.setdefault(di, {})[ci] = Z
            if n % 10 == 0 or n == len(todo):
                el = time.time() - t0
                log(f"  {n}/{len(todo)} done, {el / 60:.1f} min, eta {el / n * (len(todo) - n) / 60:.1f} min")
            if len(acc.get(di, {})) == len(lib):
                d = doms[di]
                Zd = np.stack([acc[di][c] for c in range(len(lib))])      # (14, 240, 17)
                np.savez(CACHE / f"refs_{d}.npz", Z17=Zd, conditions=np.array(lib),
                         positions=np.arange(EXTRA_START, EXTRA_START + EXTRA_COUNT), domain=d)
                del acc[di]
                log(f"  {d}: written")


def references(D, extra, td, n):
    """Standardised reference bank of n photographs per (condition, training domain), and labels."""
    from noisefp.z17 import REPRESENTATIONS, NAMES, scale_correct
    idx = REPRESENTATIONS["Z13"]
    names = [NAMES[i] for i in idx]
    Z, lib = D["Z"], D["lib"]
    tr = np.array([d for d in range(Z.shape[0]) if d != td])
    base = Z[tr][:, lib]                                                  # (9, 14, 30, 13) already
    blocks = [base.transpose(1, 0, 2, 3).reshape(len(lib), -1, base.shape[-1])]
    if n > base.shape[2]:
        take = n - base.shape[2]
        ex = np.stack([scale_correct(extra[d][:, :take, idx], names, D["scale"]) for d in tr])
        blocks.append(ex.transpose(1, 0, 2, 3).reshape(len(lib), -1, ex.shape[-1]))
    R = np.concatenate(blocks, axis=1)                                    # (14, n*9, 13)
    flat = R.reshape(-1, R.shape[-1])
    mu, sd = flat.mean(0), flat.std(0)
    sd = np.where(sd == 0, 1.0, sd)
    refs = ((R - mu) / sd).reshape(-1, R.shape[-1])
    ref_cond = np.repeat(np.arange(len(lib)), R.shape[1])
    return refs, ref_cond, mu, sd


def stage_analyze(args):
    import z13_analysis as Z
    import analyze_v2 as A
    import run_all
    doms = run_all.domains()
    extra = {}
    for di, d in enumerate(doms):
        p = CACHE / f"refs_{d}.npz"
        if not p.exists():
            raise SystemExit(f"missing {p}: run the descriptors stage")
        extra[di] = np.asarray(np.load(p, allow_pickle=True)["Z17"], float)

    D = Z.load(str(ROOT / "discrete_z13" / "cache"), scale="log")
    _, _, P2, _ = A.load_both(scale="log")
    D["P"]["specialists_14"] = (P2, D["P"]["specialists_14"][1])

    nd, ni, nc = D["Z"].shape[0], D["Z"].shape[2], len(D["novel"])
    for tb in D["toolboxes"]:
        print(f"\n=== {tb} ===")
        print(f"{'refs/cond':>10s}{'gain':>9s}{'95% CI':>20s}{'vs n=30':>10s}{'=oracle':>9s}")
        base = None
        for n in SIZES:
            vals = np.empty((nd, ni, nc, 3))
            hit = []
            for td in range(nd):
                f = Z.fold(D, tb, td)
                refs, ref_cond, mu, sd = references(D, extra, td, n)
                Q = (D["Z"][td, D["novel"]].reshape(-1, D["Z"].shape[-1]) - mu) / sd
                d2 = ((Q[:, None] - refs[None]) ** 2).sum(-1)
                sel = f["best_for_lib"][ref_cond[d2.argmin(1)]].reshape(nc, ni)
                Pq = f["Pq"].reshape(nc, ni, -1)
                routed = np.take_along_axis(Pq, sel[..., None], -1)[..., 0]
                oracle = Pq.max(-1)
                vals[td] = np.stack([Pq[..., f["fixed"]], routed, oracle], -1).transpose(1, 0, 2)
                hit.append((routed >= oracle - 1e-9).mean())
            point, draws = Z.boot(vals - vals[..., :1], n_boot=args.n_boot)
            lo, hi = Z.ci(draws[:, 1])
            if base is None:
                base = draws[:, 1]; vs = ""
            else:
                d = draws[:, 1] - base
                dlo, dhi = Z.ci(d)
                vs = f"{d.mean():+.3f}" + ("*" if not (dlo <= 0 <= dhi) else "")
            print(f"{n:10d}{point[1]:+9.3f}  [{lo:+.3f},{hi:+.3f}]{vs:>10s}{np.mean(hit):9.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["descriptors", "analyze"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    (stage_descriptors if a.stage == "descriptors" else stage_analyze)(a)


if __name__ == "__main__":
    main()
