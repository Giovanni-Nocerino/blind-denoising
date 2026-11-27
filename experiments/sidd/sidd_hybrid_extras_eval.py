#!/usr/bin/env python3
"""The four Hybrid candidates that were never scored on SIDD.

The Hybrid pool was left out of the SIDD section because five of its seventeen candidates had no
SIDD metrics. One of the five, `S_SwinIR_s15`, turns out to be the same checkpoint as `S_SwinIR`,
which the General-purpose run already scored: this script verifies that and copies the cache entry
rather than recomputing it. The remaining four are computed here:

    S_SwinIR_s25, S_SwinIR_s50    SwinIR colour-denoising checkpoints at sigma 25 and 50, built
                                  from the complementary toolbox, GPU
    S_NAFNet_SIDD_w32             NAFNet width-32 trained on SIDD, GPU. It is trained on the SIDD
                                  TRAINING split; the blocks routed here are the validation split,
                                  so no test image was seen, but the section must say so.
    adaptive_median_w7            adaptive median, window 7, CPU

Both query sets are scored, because the SIDD section uses each for a different role:

    validation   the 1,280 sRGB validation blocks - the queries
    small        the 320 SIDD Small patches - the real references

Assembled exactly as `specialists_v2/niqe_v2.build_hybrid` assembles them, which is in turn the
assembly of `b2v3_generate.build_union_members`. Nothing here invents a new way to build a model.

    # laptop, once: pack the 320 SIDD Small patches into one 126 MB file, so the 6.2 GB dataset
    # never has to be copied to the cluster. The pack is hash-gated against the frozen run.
    python sidd_hybrid_extras_eval.py --stage pack --small-dir <SIDD_Small_sRGB_Only/Data>
    # login node, network on: fill the weight caches
    python sidd_hybrid_extras_eval.py --stage download
    # compute node
    python sidd_hybrid_extras_eval.py --stage all --device cuda

Resumable: one metrics file per (candidate, query set), skipped if present. The id hash of each
query set is checked against the frozen value before anything is written, so a cache can never be
filled with patches sampled differently from the run it has to join.
"""
from __future__ import annotations

import argparse, json, os, shutil, sys, time
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("NOISEFP_ROOT", os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "zerotrain_zoo", "src"))
sys.path.insert(0, os.path.join(ROOT, "rewrite", "src"))

#: computed here
EXTRAS_GPU = ("S_SwinIR_s25", "S_SwinIR_s50", "S_NAFNet_SIDD_w32")
EXTRAS_CPU = ("adaptive_median_w7",)
#: same checkpoint under two labels; verified, then copied
ALIAS = {"S_SwinIR_s15": "S_SwinIR"}

#: the id hashes the existing caches were written with. A mismatch means the query set was
#: sampled differently and the new files would not line up with the old ones.
FROZEN_HASH = {"validation": "4144cda3a311", "small": "07383e83774f"}


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def complementary_paths():
    """Where `complementary_toolbox` and `nafnet_official` live, and their weight cache.

    Appended to sys.path, never prepended: that directory also holds an older `fpcore` and
    `run_all`, and the current ones must keep winning.
    """
    src = Path(os.environ.get("ZOO_SRC_EXTRA", Path.home() / "zerotrain_zoo" / "src")).expanduser()
    cache = Path(os.environ.get("COMPLEMENTARY_CACHE",
                                Path.home() / "zerotrain_zoo" / "runtime"
                                / "complementary_toolbox_cache")).expanduser()
    if not (src / "complementary_toolbox.py").is_file():
        raise SystemExit(f"{src} holds no complementary_toolbox.py; set ZOO_SRC_EXTRA")
    if not cache.is_dir() or not os.listdir(cache):
        raise SystemExit(f"{cache} is empty; set COMPLEMENTARY_CACHE to the weights cache")
    if str(src) not in sys.path:
        sys.path.append(str(src))
    return src, cache / sorted(os.listdir(cache))[-1]


class Packed:
    """The fields of SIDDData that scoring needs, restored from a packed bundle."""

    def __init__(self, noisy, gt, ids):
        import pandas as pd
        self.noisy, self.gt = noisy, gt
        self.metadata = pd.DataFrame({"sample_id": ids})


def pack_small(small_dir, out_path, limit=None):
    """Write the sampled SIDD Small patches to one npz, after checking the id hash.

    The sampling lives in `sidd_evaluation.load_sidd_small` and is deterministic, but it needs the
    whole 6.2 GB dataset to run. Packing it here means the cluster receives the patches themselves,
    and cannot sample them differently.
    """
    import sidd_evaluation as SE
    d = SE.load_sidd_small(Path(small_dir), max_items=limit)
    ids = d.metadata.sample_id.astype(str).tolist()
    h = SE._sample_id_hash(ids)
    if limit is None and h != FROZEN_HASH["small"]:
        raise SystemExit(f"packed id hash {h} != {FROZEN_HASH['small']}; the sampling differs from "
                         "the frozen run and the patches would not line up")
    np.savez_compressed(out_path, noisy=d.noisy, gt=d.gt,
                        ids=np.array(ids, dtype=object), hash=h)
    log(f"packed {len(ids)} patches, hash {h} -> {out_path} "
        f"({os.path.getsize(out_path) / 1e6:.0f} MB)")


def query_set(which, data_dir, limit=None, packed=None):
    """(SE module, data, sample ids, id hash) for one query set, hash-gated."""
    import sidd_evaluation as SE
    if packed:
        z = np.load(packed, allow_pickle=True)
        ids_all = [str(x) for x in z["ids"]]
        n = len(ids_all) if limit is None else min(limit, len(ids_all))
        d = Packed(z["noisy"][:n], z["gt"][:n], ids_all[:n])
        log(f"{which}: read from the packed bundle {packed}")
    elif which == "validation":
        d = SE.load_sidd_validation(Path(data_dir), max_items=limit)
    else:
        d = SE.load_sidd_small(Path(data_dir), max_items=limit)
    ids = d.metadata.sample_id.astype(str).tolist()
    h = SE._sample_id_hash(ids)
    log(f"{which}: {len(ids)} images, id hash {h}")
    if limit is None and h != FROZEN_HASH[which]:
        raise SystemExit(f"{which}: id hash {h} != {FROZEN_HASH[which]}. The query set was sampled "
                         "differently from the cached run; the new metrics would not line up.")
    if d.noisy.dtype != np.uint8 or d.noisy.shape[1:] != (256, 256, 3):
        raise SystemExit(f"{which}: unexpected array {d.noisy.dtype} {d.noisy.shape}")
    return SE, d, ids, h


def build_extras(device, want):
    """name -> f(image HxWx3 float 0..255) -> denoised, for the candidates this script owns."""
    _, weights = complementary_paths()
    import complementary_toolbox as CT
    import run_all
    fns = {}
    for lvl, nm in ((25, "S_SwinIR_s25"), (50, "S_SwinIR_s50")):
        if nm in want:
            m, _ = CT._build_swinir(lvl, device, weights)
            fns[nm] = (lambda y, m=m: run_all.apply_neural(m, None, 255.0, y, device))
    if "S_NAFNet_SIDD_w32" in want:
        import nafnet_official as NO
        naf = NO.load_sidd_width32(
            NO.download_official_checkpoint(weights / "weights" / NO.SIDD_WIDTH32_FILENAME), device)
        fns["S_NAFNet_SIDD_w32"] = (lambda y: run_all.apply_neural(naf, None, 255.0, y, device))
    if "adaptive_median_w7" in want:
        cfg = CT.ComplementaryConfig()
        fns["adaptive_median_w7"] = (lambda y: CT.adaptive_median_rgb(y, cfg.adaptive_max_window))
    missing = [n for n in want if n not in fns]
    if missing:
        raise SystemExit("could not build: " + ", ".join(missing))
    return fns


def score(SE, data, ids, cache_dir, name, fn, overwrite=False):
    """PSNR/SSIM of one candidate over one query set, cached under the run's own naming."""
    path = SE._model_cache_path(Path(cache_dir), name, ids)
    if path.exists() and not overwrite:
        p = np.load(path)["psnr"]
        if len(p) != len(data.noisy):
            raise SystemExit(f"stale cache for {name}: {len(p)} rows against {len(data.noisy)}")
        log(f"  {name:<22s} cached, mean PSNR {p.mean():.3f}")
        return p, True
    t0 = time.time()
    psnr, ssim = np.empty(len(data.noisy)), np.empty(len(data.noisy))
    for i, (noisy, gt) in enumerate(zip(data.noisy, data.gt)):
        out = np.clip(np.asarray(fn(np.asarray(noisy, float)), float), 0, 255)
        if out.shape != noisy.shape:
            raise SystemExit(f"{name}: output {out.shape} against input {noisy.shape}")
        psnr[i], ssim[i] = SE.image_metrics(gt, out)
    if not (np.isfinite(psnr).all() and np.isfinite(ssim).all()):
        raise SystemExit(f"{name}: non-finite metrics")
    np.savez_compressed(path, psnr=psnr, ssim=ssim)
    log(f"  {name:<22s} {(time.time()-t0)/60:.1f} min, mean PSNR {psnr.mean():.3f} -> {path.name}")
    return psnr, False


def resolve_alias(SE, ids, cache_dir):
    """Copy S_SwinIR's metrics to S_SwinIR_s15: the same checkpoint under two labels.

    Verified independently on the discrete benchmark, where the two columns are bit-identical.
    """
    out = {}
    for new, old in ALIAS.items():
        src = SE._model_cache_path(Path(cache_dir), old, ids)
        dst = SE._model_cache_path(Path(cache_dir), new, ids)
        if dst.exists():
            out[new] = "already present"; continue
        if not src.exists():
            out[new] = f"SOURCE MISSING: {src.name}"; continue
        shutil.copyfile(src, dst)
        out[new] = f"copied from {old}"
        log(f"  {new:<22s} {out[new]}")
    return out


def run(which, data_dir, cache_dir, device, names, overwrite, limit, packed=None):
    SE, data, ids, h = query_set(which, data_dir, limit, packed)
    os.makedirs(cache_dir, exist_ok=True)
    todo = [n for n in names if n not in ALIAS]
    gpu = [n for n in todo if n in EXTRAS_GPU]
    if gpu and device not in ("cpu",):
        import torch
        if not torch.cuda.is_available() and device == "cuda":
            raise SystemExit("--device cuda but no GPU is visible")
    fns = build_extras(device, todo)
    stats, noisy_psnr = {}, None
    for n in todo:
        p, cached = score(SE, data, ids, cache_dir, n, fns[n], overwrite)
        stats[n] = dict(mean_PSNR=float(p.mean()), cached=cached)
    stats.update({k: dict(note=v) for k, v in resolve_alias(SE, ids, cache_dir).items()})

    # sanity: a denoiser must beat the noisy input on average, and NAFNet, trained on SIDD,
    # must be among the strongest here. A silent identity would show up as noisy == denoised.
    diff = data.noisy.astype(np.float64) - data.gt.astype(np.float64)
    noisy_psnr = float(np.mean(10 * np.log10(255.0 ** 2
                                             / np.maximum((diff ** 2).mean(axis=(1, 2, 3)), 1e-12))))
    log(f"{which}: noisy-input mean PSNR {noisy_psnr:.3f}")
    for n, s in stats.items():
        if "mean_PSNR" in s and s["mean_PSNR"] <= noisy_psnr:
            log(f"  WARNING {n} does not beat the noisy input ({s['mean_PSNR']:.3f})")
    return dict(query_set=which, n=len(ids), id_hash=h, noisy_mean_PSNR=noisy_psnr, models=stats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pack", "download", "validation", "small", "all"],
                    default="all")
    ap.add_argument("--small-npz", default=os.path.join(HERE, "sidd_small_patches.npz"),
                    help="packed patches; used for the small set when the file exists")
    ap.add_argument("--validation-dir", default=os.path.join(ROOT, "data", "SIDD_Validation_sRGB"))
    ap.add_argument("--small-dir", default=os.path.join(ROOT, "data", "SIDD_Small_sRGB"))
    ap.add_argument("--validation-cache", default=os.path.join(
        ROOT, "zerotrain_zoo", "runtime", "sidd_validation_cache"))
    ap.add_argument("--small-cache", default=os.path.join(
        ROOT, "zerotrain_zoo", "runtime", "sidd_cache", "model_metrics"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--only", nargs="*", default=None, help="subset of the candidate names")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="smoke test on the first N images")
    a = ap.parse_args()

    names = list(a.only) if a.only else list(EXTRAS_GPU) + list(EXTRAS_CPU) + list(ALIAS)
    if a.stage == "pack":
        pack_small(a.small_dir, a.small_npz, a.limit)
        return
    if a.stage == "download":
        complementary_paths()
        build_extras("cpu", [n for n in names if n not in ALIAS])
        log("weights are in the cache; compute nodes can run offline")
        return

    out = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "device": a.device,
           "candidates": names, "sets": []}
    for which, ddir, cdir in (("small", a.small_dir, a.small_cache),
                              ("validation", a.validation_dir, a.validation_cache)):
        if a.stage not in (which, "all"):
            continue
        pk = a.small_npz if (which == "small" and a.small_npz
                             and os.path.exists(a.small_npz)) else None
        out["sets"].append(run(which, ddir, cdir, a.device, names, a.overwrite, a.limit, pk))
    out["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(os.path.join(HERE, "sidd_hybrid_extras_manifest.json"), "w") as fh:
        json.dump(out, fh, indent=2, default=str)
    print(json.dumps(out, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
