#!/usr/bin/env python3
"""FBCNN (the 37th candidate) on every cell set that lacks it. POST-FREEZE, 30 November 2026.

    python fbcnn_all.py prepare                 # local: clean crops + fingerprints of every noisy cell
    python fbcnn_all.py score [--sets ...]      # cluster GPU: regenerate, verify, FBCNN, PSNR (resumable)
    python fbcnn_all.py merge                   # local: assemble results/fbcnn/*.npz

FBCNN is the public colour model (Jiang, Zhang, Timofte, ICCV 2021), blind over the quality factor,
loaded and run exactly as experiments/jpeg_specialist/score_route.py (load_fbcnn) and
tools/specialists_new_conditions.denoise (float32 / 255, clip to [0, 255]); PSNR as jpeg_conditions.psnr.

SETS
  bank      18,000 parametric cells (b2v3 manifest, photographs 31-60)
  mixtures  13,500 mixture cells (mixture manifest)
  jpeg      2,700 noise + JPEG cells (tools/jpeg_conditions.corrupt)
  pg        1,800 Poisson + read cells (tools/poisson_gaussian_conditions.corrupt)
  sidd      1,280 SIDD sRGB validation blocks (cluster .mat files)
  small     320 SIDD Small patches (uploaded npz)
GATES
  inputs    every regenerated synthetic cell must match its local fingerprint (sum and sum of squares,
            rtol 1e-9); SIDD blocks must reproduce the stored noisy-input PSNR (1e-6)
  model     the JPEG-alone cells of domain 0 must reproduce the stored FBCNN PSNR
            (results/m_jpeg_fbcnn_scores.npz) within 0.01 dB
"""
from __future__ import annotations
import argparse, io, os, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mixture_design as MD                                          # noqa: E402  (paths: NF_ROOT, ZOO_ROOT)

OUT = HERE / "results" / "fbcnn"
INPUTS = HERE / "fbcnn_inputs.npz"
SIDD_DIR = Path(os.environ.get("SIDD_DIR", "data/SIDD_Validation_sRGB"))
SMALL = Path(os.environ.get("SIDD_SMALL", HERE / "sidd_small_patches.npz"))
FBCNN_SHA256 = "8b0e4ef23d59cf7ac934a342cb31a17619e4fa4a0b3374a9d78c5174312387e8"
JPEG_CONDS = [(b, q) for b in ("gaussian_15", "gaussian_25", "poisson_30") for q in (90, 70, 50)]
PG_CONDS = [(b, s) for b in ("poisson_30", "poisson_10") for s in (5, 15, 25)]
JCLEAN_Q = (90, 70, 50, 30, 10)
READ_STREAM = 20261106
T0 = time.time()
def log(m): print(f"[{time.time() - T0:7.1f}s] {m}", flush=True)


# ------------------------------------------------------------------ the single definitions of the cells
def psnr(a, b):
    e = np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)
    return 100.0 if e < 1e-12 else 10 * np.log10(255.0 ** 2 / e)


def jpeg(y, q):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(np.clip(np.rint(y), 0, 255).astype(np.uint8), "RGB").save(buf, format="JPEG", quality=int(q), subsampling=2, optimize=False)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"), dtype=np.float64)


def seed_of(di, ci, ii):
    return (di * 1_000_003 + ci * 10_007 + ii * 101) % (2 ** 32)


def _legacy():
    D = MD._design(); RA, F, R = D._legacy()
    return D, F, R


def fp(y):
    y = np.asarray(y, np.float64); return float(y.sum()), float((y * y).sum())


def test_photos():
    """{domain: [30 image ids]} in sorted order, and the domain list (sorted = the frozen order)."""
    rows = MD.load_manifest(); out = {}
    for r in rows:
        out.setdefault(r["domain_name"], set()).add(r["image_id"])
    doms = sorted(out)
    return doms, {d: sorted(out[d]) for d in doms}


def cells(name, crops):
    """Yield (key, clean, noisy) for a synthetic set; crops: {domain/image: uint8 crop}."""
    D, F, R = _legacy()
    conds = list(F.COND_NAMES)
    if name == "bank":
        man = D.load_manifest(str(MD.NF / "rewrite" / "outputs" / "b2v3")); D.register_conditions(man)
        for r in man:
            x = crops[f"{r['domain_name']}/{r['image_id']}"].astype(np.float64)
            yield D.row_key(r), x, D.noisy_of(r, clean=x)
        return
    if name == "mixtures":
        rows = MD.load_manifest(); comps = MD.components()
        for r in rows:
            x = crops[f"{r['domain_name']}/{r['image_id']}"].astype(np.float64)
            yield r["row_key"], x, MD.mixture(x, comps[r["fam_a"]], comps[r["fam_b"]], r["noise_seed"])
        return
    doms, photos = test_photos()
    for di, d in enumerate(doms):
        for ii, f in enumerate(photos[d]):
            x = crops[f"{d}/{f}"].astype(np.float64)
            if name == "jpeg":
                for b, q in JPEG_CONDS:
                    ci = conds.index(b)
                    y = R.apply_rgb(x, conds[ci], np.random.default_rng(seed_of(di, ci, ii)))
                    yield f"{b}+jpeg{q}|{d}|{f}", x, jpeg(y, q)
            elif name == "pg":
                for b, s in PG_CONDS:
                    ci = conds.index(b); seed = seed_of(di, ci, ii)
                    y = R.apply_rgb(x, conds[ci], np.random.default_rng(seed))
                    yield f"{b}+read{s}|{d}|{f}", x, np.clip(y + np.random.default_rng([seed, READ_STREAM, s]).normal(0.0, s, y.shape), 0, 255)
            elif name == "jclean0" and di == 0:
                for q in JCLEAN_Q:
                    yield f"jpeg{q}|{d}|{f}", x, jpeg(x, q)


# ------------------------------------------------------------------ local preparation
def prepare(a):
    from PIL import Image
    idx, crops_t, _ = MD.load_crops()
    crops = {k: crops_t[i] for k, i in idx.items()}
    D = MD._design(); man = D.load_manifest(str(MD.NF / "rewrite" / "outputs" / "b2v3"))
    root = Path(os.environ["ZOO_ROOT"]) / "data" / "imagenette"
    for r in man:
        k = f"{r['domain_name']}/{r['image_id']}"
        if k not in crops:
            dd = root / r["domain_name"]; dd = dd / "val" if (dd / "val").is_dir() else dd
            im = np.asarray(Image.open(dd / r["image_id"]).convert("RGB"))
            h, w = im.shape[:2]; i0, j0 = (h - 256) // 2, (w - 256) // 2
            crops[k] = im[i0:i0 + 256, j0:j0 + 256]
    pack = {}
    for name in ("bank", "jpeg", "pg", "jclean0"):
        keys, fps = [], []
        for k, x, y in cells(name, crops):
            keys.append(k); fps.append(fp(y))
        pack[f"{name}_keys"] = np.array(keys); pack[f"{name}_fp"] = np.array(fps)
        log(f"{name}: {len(keys)} fingerprints")
    ck = sorted(crops)
    pack["crop_keys"] = np.array(ck); pack["crops"] = np.stack([crops[k] for k in ck]).astype(np.uint8)
    z = np.load(MD.HERE.parent.parent / "submission" / "raw" / "sidd" / "validation_cache" / "validation_z17.npz", allow_pickle=True)
    pack["sidd_ids"] = z["ids"]; pack["sidd_noisy_psnr"] = z["noisy_psnr"]
    np.savez_compressed(INPUTS, **pack)
    log(f"wrote {INPUTS} ({INPUTS.stat().st_size / 1e6:.0f} MB)")


# ------------------------------------------------------------------ cluster scoring
def load_fbcnn(dev):
    import hashlib, importlib.util, torch
    repo = Path(os.environ.get("FBCNN_REPO", "FBCNN"))
    w = repo / "model_zoo" / "fbcnn_color.pth"
    h = hashlib.sha256(w.read_bytes()).hexdigest()
    if h != FBCNN_SHA256:
        raise SystemExit(f"fbcnn_color.pth sha256 {h} != {FBCNN_SHA256}")
    spec = importlib.util.spec_from_file_location("network_fbcnn", repo / "models" / "network_fbcnn.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    net = mod.FBCNN(in_nc=3, out_nc=3, nc=[64, 128, 256, 512], nb=4, act_mode="R")
    net.load_state_dict(torch.load(str(w), map_location="cpu", weights_only=True), strict=True)

    class Blind(torch.nn.Module):
        def __init__(self, n):
            super().__init__(); self.n = n
        def forward(self, x):
            return self.n(x)[0]
    return Blind(net).eval().to(dev)


def denoise(model, noisy, dev, batch):
    import torch
    out = np.empty(noisy.shape, dtype=np.float64)
    with torch.no_grad():
        for i in range(0, len(noisy), batch):
            t = torch.as_tensor(np.asarray(noisy[i:i + batch], dtype=np.float32) / 255.0)
            o = model(t.permute(0, 3, 1, 2).to(dev)).permute(0, 2, 3, 1).cpu().numpy() * 255.0
            out[i:i + batch] = np.clip(o, 0, 255)
    return out


def _score_stream(model, dev, it, batch, expected=None, chunk=240):
    keys, P, buf = [], [], []
    def flush():
        X = np.stack([b[1] for b in buf]); Y = np.stack([b[2] for b in buf])
        den = denoise(model, Y, dev, batch)
        P.extend(psnr(x, d) for x, d in zip(X, den)); keys.extend(b[0] for b in buf); buf.clear()
    for k, x, y in it:
        if expected is not None:
            s, q = expected[k]; s2, q2 = fp(y)
            if abs(s - s2) > 1e-9 * abs(s) or abs(q - q2) > 1e-9 * abs(q):
                raise SystemExit(f"input gate failed at {k}: regenerated cell differs from the local fingerprint")
        buf.append((k, x, y))
        if len(buf) >= chunk:
            flush()
    if buf:
        flush()
    return keys, np.array(P)


def score(a):
    import torch
    if a.require_cuda and not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    z = np.load(INPUTS, allow_pickle=True)
    crops = {str(k): c for k, c in zip(z["crop_keys"], z["crops"])}
    fps = {n: {str(k): tuple(v) for k, v in zip(z[f"{n}_keys"], z[f"{n}_fp"])} for n in ("bank", "jpeg", "pg", "jclean0")}
    model = load_fbcnn(dev); log(f"FBCNN on {dev}, torch {torch.__version__}")
    # model gate
    ref = np.load(HERE / "m_jpeg_fbcnn_scores.npz", allow_pickle=True)
    keys, P = _score_stream(model, dev, cells("jclean0", crops), a.batch, fps["jclean0"])
    doms, photos = test_photos(); qs = [str(x) for x in ref["jpeg_conditions"]]
    want = np.array([ref["P_jpeg"][0, qs.index(k.split("|")[0]), photos[doms[0]].index(k.split("|")[2])] for k in keys])
    gap = float(np.abs(P - want).max()); log(f"model gate: max |dPSNR| {gap:.4f} dB on {len(P)} JPEG-alone cells")
    if gap > 0.01:
        raise SystemExit("model gate failed")
    for name in a.sets:
        f = OUT / f"{name}.npz"
        if f.exists():
            log(f"{name}: already scored"); continue
        t = time.time()
        if name in ("bank", "mixtures", "jpeg", "pg"):
            exp = fps.get(name)
            if name == "mixtures":
                exp = {r["row_key"]: (r["noisy_sum"], r["noisy_sumsq"]) for r in MD.load_manifest()}
            keys, P = _score_stream(model, dev, cells(name, crops), a.batch, exp)
        elif name == "sidd":
            import scipy.io as sio
            Nz = sio.loadmat(SIDD_DIR / "ValidationNoisyBlocksSrgb.mat")["ValidationNoisyBlocksSrgb"]
            Gt = sio.loadmat(SIDD_DIR / "ValidationGtBlocksSrgb.mat")["ValidationGtBlocksSrgb"]
            ids = [str(x) for x in z["sidd_ids"]]
            def it():
                for i, k in enumerate(ids):
                    a_, b_ = int(k.split("_")[1]), int(k.split("_block_")[1])
                    x = Gt[a_, b_].astype(np.float64); y = Nz[a_, b_].astype(np.float64)
                    if abs(psnr(x, y) - float(z["sidd_noisy_psnr"][i])) > 1e-6:
                        raise SystemExit(f"SIDD input gate failed at {k}")
                    yield k, x, y
            keys, P = _score_stream(model, dev, it(), a.batch)
        elif name == "small":
            s = np.load(SMALL, allow_pickle=True)
            keys, P = _score_stream(model, dev, ((str(k), g.astype(np.float64), n.astype(np.float64))
                                                 for k, g, n in zip(s["ids"], s["gt"], s["noisy"])), a.batch)
        if not np.isfinite(P).all():
            raise SystemExit(f"{name}: non-finite PSNR")
        np.savez(f, keys=np.array(keys), P=P, device=str(dev), torch=torch.__version__)
        log(f"{name}: {len(P)} cells in {(time.time() - t) / 60:.1f} min, mean PSNR {P.mean():.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "score"])
    ap.add_argument("--sets", nargs="+", default=["jpeg", "pg", "small", "sidd", "mixtures", "bank"])
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--require-cuda", action="store_true")
    a = ap.parse_args(); {"prepare": prepare, "score": score}[a.stage](a)


if __name__ == "__main__":
    main()
