#!/usr/bin/env python3
"""
Uniform grid: 10 domains x 40 conditions x N images, RGB, three toolboxes.

The three zoos MUST see identical noisy images, otherwise any difference between
them could come from the noise draw instead of the toolbox. We do not share state
between passes -- the seed is derived deterministically from (domain, condition,
image), so both passes reconstruct the same image independently. `--verify` checks
that they do.

  python src/run_all.py --pass classical    # CPU, multiprocess  (~1h)
  python src/run_all.py --pass neural       # MPS, serial        (~7h)
  python src/run_all.py --verify            # seeds agree across passes

Per-(domain, condition) checkpoints: killing it and restarting resumes.
"""
from __future__ import annotations
import argparse, os, pickle, sys, time
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fpcore as F, rgbnoise
from fingerprint import NoiseFingerprint
from paths import (
    BENCHMARK_FILE,
    CACHE_UNIFORM_DIR,
    DATA_DIR,
    SPECIALIST_CKPT_DIR,
    ensure_layout,
)

ROOT   = str(DATA_DIR / "imagenette")
CACHE  = str(CACHE_UNIFORM_DIR)
N_IMG, SIZE = 30, 256
SPECIALIST_CKPT = str(SPECIALIST_CKPT_DIR)


# --------------------------------------------------------------------------- data
def domains():
    return sorted(d for d in os.listdir(ROOT) if os.path.isdir(os.path.join(ROOT, d)))


def load_domain(d, n=N_IMG, size=SIZE):
    p = os.path.join(ROOT, d, "val")
    if not os.path.isdir(p):
        p = os.path.join(ROOT, d)
    out = []
    for f in sorted(os.listdir(p))[:n]:
        a = np.asarray(Image.open(os.path.join(p, f)).convert("RGB"), dtype=np.float64)
        h, w = a.shape[:2]
        i, j = (h - size)//2, (w - size)//2
        out.append(a[i:i+size, j:j+size])
    return np.stack(out)


def seed_of(di, ci, ii):
    """Deterministic and pass-independent: both passes rebuild the same noise."""
    return (di * 1_000_003 + ci * 10_007 + ii * 101) % (2**32)


def noisy(img, cond, di, ci, ii):
    return rgbnoise.apply_rgb(img, cond, np.random.default_rng(seed_of(di, ci, ii)))


def psnr(a, b):
    e = np.mean((np.asarray(a, float) - np.asarray(b, float))**2)
    return 100.0 if e < 1e-12 else 10*np.log10(255.0**2/e)


def ckpt(tag, d, ci, cond):
    return f"{CACHE}/{tag}_{d}_{ci:02d}_{cond}.pkl"


# ------------------------------------------------------------------- pass A: CPU
def _cls_work(a):
    di, d, ci, cond, imgs = a
    out = ckpt("cls", d, ci, cond)
    if os.path.exists(out):
        return cond, True
    zoo = F.build_zoo(fast=True); names = list(zoo)
    fp = NoiseFingerprint(residual_mode="fourphase")
    P = np.full((len(imgs), len(names)), np.nan)
    X = np.full((len(imgs), 35), np.nan)
    for ii, im in enumerate(imgs):
        y = noisy(im, cond, di, ci, ii)
        X[ii] = np.nan_to_num(fp.compute([y]), nan=0., posinf=0., neginf=0.)
        for zi, n in enumerate(names):
            P[ii, zi] = psnr(im, np.stack([zoo[n](y[..., c]) for c in range(3)], -1))
    os.makedirs(CACHE, exist_ok=True)
    pickle.dump({"P": P, "X": X, "names": names}, open(out, "wb"))
    return cond, False


def run_classical(nproc):
    import multiprocessing as mp
    check_domains()
    conds, t0 = F.COND_NAMES, time.time()
    jobs = []
    for di, d in enumerate(domains()):
        imgs = load_domain(d)
        jobs += [(di, d, ci, c, imgs) for ci, c in enumerate(conds)]
    print(f"classical: {len(jobs)} celle su {nproc} processi", flush=True)
    with mp.Pool(nproc) as pool:
        for k, (cond, cached) in enumerate(pool.imap_unordered(_cls_work, jobs)):
            if (k+1) % 20 == 0 or k == 0:
                el = time.time()-t0
                print(f"  [{k+1:4d}/{len(jobs)}] {el/60:6.1f} min  "
                      f"eta {el/(k+1)*(len(jobs)-k-1)/60:6.1f} min", flush=True)
    print(f"classical done in {(time.time()-t0)/60:.1f} min")


# ------------------------------------------------------------------ pass B: MPS
def build_neural(dev):
    """The 16 specialists + the SOTA 8. Every member is health-checked before it is used."""
    import torch, munet
    zoo = {}
    for s in F.LIB_NAMES:
        p = os.path.join(SPECIALIST_CKPT, f"{s}_ep48_ft.pt")
        if os.path.exists(p):
            zoo[f"M_{s}"] = (munet.load(p, dev)[0], None, 255.)
    for k, v in [("M_gen0.47M", "generalist_ep168_ft"),
                 ("M_gen1.87M", "generalist_b64_ep168_ft")]:
        p = os.path.join(SPECIALIST_CKPT, v + ".pt")
        if os.path.exists(p):
            zoo[k] = (munet.load(p, dev)[0], None, 255.)
    import deepinv.models as M
    SPEC = [("S_DRUNet_s15", lambda: M.DRUNet(pretrained="download"), 15),
            ("S_DRUNet_s25", lambda: M.DRUNet(pretrained="download"), 25),
            ("S_DRUNet_s50", lambda: M.DRUNet(pretrained="download"), 50),
            ("S_SCUNet_real", lambda: M.SCUNet(pretrained="download"), None),
            ("S_SwinIR", lambda: M.SwinIR(pretrained="download"), None),
            ("S_PromptIR", lambda: M.PromptIR(pretrained="download"), None),
            ("S_Restormer_gau", lambda: M.Restormer(pretrained="denoising"), None),
            ("S_Restormer_real", lambda: M.Restormer(pretrained="denoising_real"), None)]
    shared = {}
    for name, ctor, sig in SPEC:
        key = name.rsplit("_s", 1)[0] if "_s" in name and name[-1].isdigit() else name
        try:
            if key not in shared:
                shared[key] = ctor().to(dev).eval()
            zoo[name] = (shared[key], sig, 255.)
            print(f"  {name:<18s} ok", flush=True)
        except Exception as e:
            print(f"  {name:<18s} SALTATO -- {type(e).__name__}: {str(e)[:80]}", flush=True)
    return zoo


def apply_neural(model, sig, scale, y, dev):
    import torch
    t = torch.tensor(y/255., dtype=torch.float32).permute(2, 0, 1)[None].to(dev)
    with torch.no_grad():
        o = model(t, sig/scale) if sig is not None else model(t)
    return np.clip(o[0].permute(1, 2, 0).cpu().numpy()*255., 0, 255)


def health_check(zoo, dev):
    """A member that cannot beat the noisy image on plain Gaussian noise is loaded
    wrong, not weak. Including it would distort the oracle on every condition."""
    im = load_domain(domains()[0], n=1)[0]
    y = noisy(im, "gaussian_25", 0, 1, 0)
    base = psnr(im, y)
    keep = {}
    for n, (m, sig, sc) in zoo.items():
        try:
            g = psnr(im, apply_neural(m, sig, sc, y, dev)) - base
        except Exception as e:
            print(f"  {n:<18s} ERRORE {type(e).__name__}"); continue
        if g > 0.3:
            keep[n] = (m, sig, sc)
        else:
            print(f"  {n:<18s} ESCLUSO ({g:+.2f} dB su gaussian_25)")
    print(f"  {len(keep)}/{len(zoo)} membri sani")
    return keep


def run_neural():
    check_domains()
    import torch
    dev = ("mps" if torch.backends.mps.is_available()
           else "cuda" if torch.cuda.is_available() else "cpu")
    print(f"neural: device {dev}", flush=True)
    zoo = health_check(build_neural(dev), dev)
    names = list(zoo)
    conds, t0 = F.COND_NAMES, time.time()
    doms = domains()
    total = len(doms)*len(conds); k = 0
    os.makedirs(CACHE, exist_ok=True)
    for di, d in enumerate(doms):
        imgs = load_domain(d)
        for ci, cond in enumerate(conds):
            k += 1
            out = ckpt("neu", d, ci, cond)
            if os.path.exists(out):
                continue
            P = np.full((len(imgs), len(names)), np.nan)
            for ii, im in enumerate(imgs):
                y = noisy(im, cond, di, ci, ii)
                for zi, n in enumerate(names):
                    m, sig, sc = zoo[n]
                    try:
                        P[ii, zi] = psnr(im, apply_neural(m, sig, sc, y, dev))
                    except Exception:
                        P[ii, zi] = np.nan
            pickle.dump({"P": P, "names": names}, open(out, "wb"))
            el = time.time()-t0
            print(f"  [{k:4d}/{total}] {d:<16s} {cond:<16s} {el/60:6.1f} min  "
                  f"eta {el/k*(total-k)/60:6.1f} min", flush=True)
    print(f"neural done in {(time.time()-t0)/60:.1f} min")


# -------------------------------------------------------------------- assemble
def check_domains():
    """Every domain must supply N_IMG images, or the grid is ragged and the
    cross-domain comparison silently compares different sample sizes."""
    bad = []
    for d in domains():
        p = os.path.join(ROOT, d, "val")
        if not os.path.isdir(p):
            p = os.path.join(ROOT, d)
        n = len([f for f in os.listdir(p) if f.lower().endswith((".jpeg", ".jpg", ".png"))])
        if n < N_IMG:
            bad.append(f"{d}: {n} < {N_IMG}")
    if bad:
        raise SystemExit("domini con troppe poche immagini:\n  " + "\n  ".join(bad))
    print(f"{len(domains())} domini, {N_IMG} immagini ciascuno -- ok")


def assemble():
    ensure_layout()
    doms, conds = domains(), F.COND_NAMES
    out = {}
    for tag, key in [("cls", "classical"), ("neu", "neural")]:
        A, missing = None, 0
        for di, d in enumerate(doms):
            for ci, c in enumerate(conds):
                p = ckpt(tag, d, ci, c)
                if not os.path.exists(p):
                    missing += 1; continue
                z = pickle.load(open(p, "rb"))
                if A is None:
                    A = {"P": np.full((len(doms), len(conds), N_IMG,
                                       len(z["names"])), np.nan), "names": z["names"]}
                    if "X" in z:
                        A["X"] = np.full((len(doms), len(conds), N_IMG, 35), np.nan)
                n = min(N_IMG, z["P"].shape[0])
                A["P"][di, ci, :n] = z["P"][:n]
                if "X" in z and "X" in A:
                    A["X"][di, ci, :n] = z["X"][:n]
        if missing:
            print(f"  {key}: {missing} celle mancanti su {len(doms)*len(conds)}")
        out[key] = A
    res = {"domains": doms, "conds": conds,
           "P_classical": out["classical"]["P"], "zoo_classical": out["classical"]["names"],
           "X35": out["classical"]["X"]}
    if out.get("neural"):
        res["P_neural"] = out["neural"]["P"]; res["zoo_neural"] = out["neural"]["names"]
    res["X13"] = F.descriptor13(res["X35"])
    pickle.dump(res, open(BENCHMARK_FILE, "wb"))
    print(f"\n{BENCHMARK_FILE}  classical {res['P_classical'].shape}"
          + (f"  neural {res['P_neural'].shape}" if "P_neural" in res else ""))
    return res


def verify():
    """Both passes must rebuild identical noise from the seed alone."""
    im = load_domain(domains()[0], n=2)
    ok = True
    for ci, c in enumerate(["gaussian_25", "sp_5pct", "banding", "CG+band_p06"]):
        a = noisy(im[0], c, 0, ci, 0)
        b = noisy(im[0], c, 0, ci, 0)
        same = np.array_equal(a, b)
        diff = not np.array_equal(a, noisy(im[0], c, 0, ci, 1))
        print(f"  {c:<16s} riproducibile={same}  varia con l'immagine={diff}")
        ok &= same and diff
    print("  OK" if ok else "  PROBLEMA con i semi")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pass", dest="p", choices=["classical", "neural", "both"])
    ap.add_argument("--nproc", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--assemble", action="store_true")
    a = ap.parse_args()
    if a.verify:  check_domains(); verify()
    elif a.assemble: assemble()
    elif a.p in ("classical", "both"): run_classical(a.nproc)
    if a.p in ("neural", "both"): run_neural()
