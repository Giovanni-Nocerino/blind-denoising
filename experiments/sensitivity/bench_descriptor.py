#!/usr/bin/env python3
"""Wall-clock cost of extracting the D13 descriptor from one 256x256 RGB image.

    python bench_descriptor.py --images-dir /path/to/imagenette/val
    python bench_descriptor.py                      # synthetic images, no data needed
    python bench_descriptor.py --threads 0          # let BLAS/FFT use every core

The paper quotes a per-image cost "on one CPU core", so the default pins every threading
layer to one thread. That pinning only works if it happens BEFORE numpy is imported, which
is why the environment is set at the top of this file and numpy is imported afterwards.

What is reported, per image and over images:
    total           z17 end to end, which is what a deployed router pays
    polyphase       coordinates 1-9, the four-phase residual block
    structural      coordinates 10-13, the deconvolved-PSD block (Welch, the expensive part)
The split is timed in separate passes, so total is not exactly the sum of the two.

Timing hygiene: a warm-up pass is discarded (first-call FFT planning and import-time lazy
work would otherwise land in image 1), every image is timed with perf_counter, and the
median is reported alongside the mean because the distribution has a right tail from OS
scheduling. Quote the median.

Writes a JSON with the full per-image vector and the machine's identity, so the number in
the paper has a file behind it.
"""
from __future__ import annotations

import argparse
import os

# --- thread pinning, before numpy ------------------------------------------------------
_P = argparse.ArgumentParser(add_help=False)
_P.add_argument("--threads", type=int, default=1)
_pre, _ = _P.parse_known_args()
if _pre.threads > 0:
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[_v] = str(_pre.threads)          # VECLIB is the one Accelerate reads on macOS

import json                                        # noqa: E402
import platform                                    # noqa: E402
import subprocess                                  # noqa: E402
import sys                                         # noqa: E402
import time                                        # noqa: E402

import numpy as np                                 # noqa: E402

EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".JPEG")


# --- the descriptor --------------------------------------------------------------------
def load_descriptor(repo: str):
    """Import z17/z13 from the bundle. Returns (fn, name, source_sha256)."""
    import hashlib
    cands = [
        (os.path.join(repo, "Experiments", "rewrite", "src"), "noisefp.z17", "z17"),
        (os.path.join(repo, "Final", "lib"), "z13_final", "z17"),
        (os.path.join(repo, "Final", "code", "descriptor"), "z17", "z17"),
        (os.path.join(repo, "Final", "code", "descriptor"), "z13", "z13"),
        # cluster layout: the package lives at /path/to/src, with rewrite/src symlinked to it
        (os.path.join(repo, "rewrite", "src"), "noisefp.z17", "z17"),
        (os.path.join(repo, "src"), "noisefp.z17", "z17"),
    ]
    for path, mod, attr in cands:
        if not os.path.isdir(path):
            continue
        sys.path.insert(0, path)
        try:
            m = __import__(mod, fromlist=[attr])
        except Exception:
            sys.path.pop(0)
            continue
        fn = getattr(m, attr, None)
        if fn is None:
            continue
        src = getattr(m, "__file__", None)
        sha = ""
        if src and os.path.exists(src):
            sha = hashlib.sha256(open(src, "rb").read()).hexdigest()
        return fn, f"{mod}.{attr}", sha
    raise SystemExit("could not import the descriptor; pass --repo pointing at the repository root")


def load_blocks(repo: str):
    """The two halves, for the breakdown. Returns (nine_fn, structural_fn) or (None, None)."""
    for path, mod in [(os.path.join(repo, "Final", "code", "descriptor"), "z13"),
                      (os.path.join(repo, "Experiments", "rewrite", "src"), "noisefp.z13"),
                      (os.path.join(repo, "rewrite", "src"), "noisefp.z13"),
                      (os.path.join(repo, "src"), "noisefp.z13")]:
        if not os.path.isdir(path):
            continue
        sys.path.insert(0, path)
        try:
            m = __import__(mod, fromlist=["four_phase", "structural"])
        except Exception:
            sys.path.pop(0)
            continue
        fp = getattr(m, "four_phase", None)
        st = getattr(m, "structural", None)
        if fp is None or st is None:
            continue

        def nine(img, _m=m, _fp=fp):
            """Coordinates 1-9 only: the four-phase residual, its moments, lag and bands."""
            chans = [np.asarray(img, float)[..., c] for c in range(3)]
            rs, ms = [], []
            for ch in chans:
                r, mm = _fp(ch)
                rs += r
                ms += mm
            flat_r = np.concatenate([x.ravel() for x in rs])
            flat_m = np.concatenate([x.ravel() for x in ms])
            _m._marginal(flat_r)
            _m._sig_slope(_m._sig_vbins(flat_r, flat_m))
            [_m._autocorr01(p) for p in rs]
            np.mean([_m._radial_bands(p) for p in rs], axis=0)

        def structural(img, _st=st):
            a = np.asarray(img, float)
            _st(a.mean(-1))

        return nine, structural
    return None, None


# --- images ----------------------------------------------------------------------------
def load_images(n: int, size: int, image_dir: str | None):
    if image_dir:
        from PIL import Image
        root = os.path.abspath(os.path.expanduser(image_dir))
        paths = []
        for dp, _, fs in os.walk(root):
            paths += [os.path.join(dp, f) for f in fs if f.lower().endswith(tuple(e.lower() for e in EXT))]
        paths.sort()
        out = []
        for f in paths:
            if len(out) >= n:
                break
            try:
                with Image.open(f) as im:
                    a = np.asarray(im.convert("RGB"), dtype=np.float64)
            except Exception:
                continue
            h, w = a.shape[:2]
            if h < size or w < size:
                continue
            i, j = (h - size) // 2, (w - size) // 2
            out.append(np.ascontiguousarray(a[i:i + size, j:j + size]))
        if len(out) >= n:
            return out, f"{len(out)} photographs from {root}"
    rng = np.random.default_rng(0)
    out = []
    for _ in range(n):
        F = np.fft.fft2(rng.normal(0, 1, (size, size)))
        fy, fx = np.meshgrid(np.fft.fftfreq(size), np.fft.fftfreq(size), indexing="ij")
        img = np.real(np.fft.ifft2(F / (np.sqrt(fy ** 2 + fx ** 2) + 1e-3) ** 1.2))
        img = (img - img.min()) / (img.max() - img.min() + 1e-9)
        base = np.clip(20 + 215 * img, 0, 255)
        out.append(np.ascontiguousarray(np.stack([base] * 3, -1) + rng.normal(0, 25, (size, size, 3))))
    return out, "synthetic band-limited textures"


# --- the machine -----------------------------------------------------------------------
def cpu_model() -> str:
    try:
        if sys.platform == "darwin":
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                           text=True).strip()
        for line in open("/proc/cpuinfo"):
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def blas_info() -> str:
    try:
        cfg = np.__config__.CONFIG                                  # numpy >= 2
        b = cfg.get("Build Dependencies", {}).get("blas", {})
        return f"{b.get('name', '?')} {b.get('version', '')}".strip()
    except Exception:
        pass
    try:
        import io
        import contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            np.__config__.show()
        for line in buf.getvalue().splitlines():
            if any(k in line.lower() for k in ("openblas", "mkl", "accelerate", "blis")):
                return line.strip()
    except Exception:
        pass
    return "unknown"


def environment(threads: int) -> dict:
    return {
        "cpu": cpu_model(),
        "logical_cores": os.cpu_count(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "blas": blas_info(),
        "threads_requested": threads if threads > 0 else "unpinned",
        "thread_env": {k: os.environ.get(k) for k in
                       ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                        "VECLIB_MAXIMUM_THREADS")},
        "hostname": platform.node(),
    }


# --- timing ----------------------------------------------------------------------------
def time_fn(fn, images, repeats: int, warmup: int) -> np.ndarray:
    """(n_images, repeats) seconds. The warm-up passes are executed and discarded."""
    for _ in range(warmup):
        fn(images[0])
    t = np.empty((len(images), repeats))
    for r in range(repeats):
        for i, im in enumerate(images):
            t0 = time.perf_counter()
            fn(im)
            t[i, r] = time.perf_counter() - t0
    return t


def summarise(t: np.ndarray) -> dict:
    v = t.min(axis=1) * 1e3                      # best repeat per image: least OS interference
    allv = t.ravel() * 1e3
    return {"n_images": int(t.shape[0]), "repeats": int(t.shape[1]),
            "median_ms": float(np.median(v)), "mean_ms": float(v.mean()),
            "sd_ms": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "min_ms": float(allv.min()), "p95_ms": float(np.percentile(allv, 95)),
            "per_image_ms": [round(x, 4) for x in v.tolist()]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=os.path.expanduser("/path/to/this/bundle"),
                    help="repository root that holds Final/ and Experiments/")
    ap.add_argument("--images-dir", default=None, help="omit to use synthetic textures")
    ap.add_argument("--n-images", type=int, default=50)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--threads", type=int, default=1, help="0 leaves every core available")
    ap.add_argument("--out", default="descriptor_cost.json")
    a = ap.parse_args()

    fn, name, sha = load_descriptor(a.repo)
    images, src = load_images(a.n_images, a.size, a.images_dir)
    env = environment(a.threads)

    print(f"descriptor : {name}  sha256 {sha[:12] or 'n/a'}")
    print(f"images     : {len(images)} x {a.size}x{a.size}x3 -- {src}")
    print(f"machine    : {env['cpu']}  ({env['logical_cores']} logical cores)")
    print(f"             {env['platform']}")
    print(f"             python {env['python']}, numpy {env['numpy']}, blas {env['blas']}")
    print(f"threads    : {env['threads_requested']}")
    print(f"protocol   : {a.warmup} warm-up passes discarded, "
          f"{a.repeats} repeats per image, best repeat kept\n")

    res = {"environment": env, "descriptor": {"entry": name, "source_sha256": sha},
           "images": {"n": len(images), "size": a.size, "source": src},
           "protocol": {"warmup": a.warmup, "repeats": a.repeats,
                        "statistic": "best repeat per image, then median over images"}}

    res["total"] = summarise(time_fn(fn, images, a.repeats, a.warmup))
    t = res["total"]
    print(f"{'total':12s} median {t['median_ms']:7.2f} ms   mean {t['mean_ms']:7.2f} "
          f"+/- {t['sd_ms']:.2f}   min {t['min_ms']:7.2f}   p95 {t['p95_ms']:7.2f}")

    nine, structural = load_blocks(a.repo)
    if nine is not None:
        for label, f in (("polyphase", nine), ("structural", structural)):
            try:
                res[label] = summarise(time_fn(f, images, a.repeats, a.warmup))
            except Exception as e:                       # a block moved; the total still stands
                print(f"{label:12s} skipped ({type(e).__name__})")
                continue
            s = res[label]
            print(f"{label:12s} median {s['median_ms']:7.2f} ms   mean {s['mean_ms']:7.2f} "
                  f"+/- {s['sd_ms']:.2f}   min {s['min_ms']:7.2f}   p95 {s['p95_ms']:7.2f}")

    json.dump(res, open(a.out, "w"), indent=2)
    print(f"\nwritten {a.out}")
    print(f"\nquote the median: {t['median_ms']:.1f} ms per {a.size}x{a.size} RGB image on "
          f"{'one core' if a.threads == 1 else str(a.threads) + ' threads'} of "
          f"{env['cpu']}")


if __name__ == "__main__":
    main()
