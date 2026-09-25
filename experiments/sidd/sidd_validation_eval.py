#!/usr/bin/env python3
"""SIDD sRGB validation blocks: per-candidate PSNR/SSIM for the 33 discrete-suite candidates, plus Z17.

    python sidd_validation_eval.py --stage download                     # login node, network on
    python sidd_validation_eval.py --stage all  --specialist-dir /path/to/specialist_checkpoints

Candidates: Classical (11), Specialists (14), General-purpose (8) - exactly the columns of the
discrete benchmark, so the synthetic calibration library can route these blocks. Hybrid is NOT run
(four members were never evaluated on SIDD; one, S_NAFNet_SIDD_w32, is trained on SIDD).

Everything is resumable: one metric file per candidate, named by the hash of the block ids
(the same convention as the SIDD Small run), and one descriptor file.

Outputs in --cache-dir:
    metrics_<model>_<hash>.npz     psnr (1280,), ssim (1280,)
    validation_z17.npz              Z17 (1280, 17), ids, noisy_psnr, hash
    manifest.json                   what was run, with timings
"""
from __future__ import annotations
import argparse, json, os, sys, time
from hashlib import sha256

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                                   # NoiseFingerprinting/
sys.path.insert(0, os.path.join(ROOT, "zerotrain_zoo", "src"))
sys.path.insert(0, os.path.join(ROOT, "rewrite", "src"))

CLASSICAL = ['gauss_s0.6', 'gauss_s1.2', 'gauss_s2.4', 'median_3', 'median_5', 'tv_0.05',
             'tv_0.15', 'wavelet', 'bilateral', 'wiener_5', 'notch']
SPECIALISTS = ['M_gaussian_15', 'M_gaussian_25', 'M_gaussian_50', 'M_laplacian_25',
               'M_uniform_25', 'M_poisson_30', 'M_poisson_10', 'M_speckle_10', 'M_speckle_20',
               'M_sp_5pct', 'M_corr_gauss', 'M_banding', 'M_aniso_h', 'M_annular_mid']
GENERAL = ['S_DRUNet_s15', 'S_DRUNet_s25', 'S_DRUNet_s50', 'S_SCUNet_real', 'S_SwinIR',
           'S_PromptIR', 'S_Restormer_gau', 'S_Restormer_real']
ALL_MODELS = CLASSICAL + SPECIALISTS + GENERAL


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_blocks(data_dir, limit):
    import sidd_evaluation as SE
    sidd = SE.load_sidd_validation(data_dir, max_items=limit)
    assert sidd.noisy.dtype == np.uint8 and sidd.noisy.shape[1:] == (256, 256, 3), sidd.noisy.shape
    if limit is None:
        assert len(sidd.noisy) == 1280, f"expected 1280 blocks, got {len(sidd.noisy)}"
    ids = sidd.metadata.sample_id.astype(str).tolist()
    h = sha256("\n".join(ids).encode("utf-8")).hexdigest()[:12]
    diff = sidd.noisy.astype(np.float64) - sidd.gt.astype(np.float64)
    noisy_psnr = 10 * np.log10(255.0 ** 2 / np.maximum((diff ** 2).mean(axis=(1, 2, 3)), 1e-12))
    log(f"{len(ids)} blocks loaded, id hash {h}, noisy PSNR median {np.median(noisy_psnr):.2f} dB")
    if not (20 < np.median(noisy_psnr) < 45):
        raise RuntimeError("noisy-vs-GT PSNR is implausible: is the GT file the sRGB one?")
    return SE, sidd, ids, h, noisy_psnr


def stage_download():
    """Populate the torch/HF caches on a node WITH network. Compute nodes have none."""
    import run_all
    log("building the General-purpose models on CPU to fill the weight caches")
    zoo = run_all.build_neural("cpu")
    missing = [m for m in GENERAL if m not in zoo]
    if missing:
        raise RuntimeError(f"could not build {missing}")
    log("all eight General-purpose models available offline")


def stage_descriptors(cache_dir, ids, h, noisy, noisy_psnr):
    from noisefp.z17 import z17, NAMES
    path = os.path.join(cache_dir, "validation_z17.npz")
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        if str(z["hash"]) == h:
            log("descriptors already cached")
            return
    t0 = time.time()
    Z = np.stack([z17(b.astype(np.float64)) for b in noisy])
    assert np.isfinite(Z).all()
    np.savez(path, Z17=Z, names=np.array(NAMES), ids=np.array(ids, dtype=object),
             noisy_psnr=noisy_psnr, hash=h)
    log(f"Z17 for {len(Z)} blocks in {time.time() - t0:.0f}s -> {path}")


def stage_models(SE, sidd, names, cache_dir, device, batch_size, specialist_dir):
    import run_all
    if any(n.startswith("M_") for n in names):
        if not specialist_dir or not os.path.isdir(specialist_dir):
            raise SystemExit("--specialist-dir must point to the folder with the *_ep48_ft.pt checkpoints")
        run_all.SPECIALIST_CKPT = specialist_dir
        found = sorted(f for f in os.listdir(specialist_dir) if f.endswith("_ep48_ft.pt"))
        log(f"specialist checkpoints found: {len(found)}")
    t0 = time.time()
    psnr, ssim, audit = SE.evaluate_denoisers(sidd, names, cache_dir, device=device,
                                             batch_size=batch_size)
    log(f"{len(names)} models done in {(time.time() - t0) / 60:.1f} min")
    print(audit.to_string(index=False), flush=True)
    return audit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["download", "descriptors", "classical", "neural", "all"],
                    default="all")
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data", "SIDD_Validation_sRGB"))
    ap.add_argument("--cache-dir", default=os.path.join(ROOT, "zerotrain_zoo", "runtime",
                                                        "sidd_validation_cache"))
    ap.add_argument("--specialist-dir", default=os.environ.get("SPECIALIST_DIR"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="smoke test on the first N blocks")
    a = ap.parse_args()

    if a.stage == "download":
        stage_download()
        return
    cache = a.cache_dir if a.limit is None else os.path.join(a.cache_dir, f"smoke_{a.limit}")
    os.makedirs(cache, exist_ok=True)
    SE, sidd, ids, h, noisy_psnr = load_blocks(a.data_dir, a.limit)

    manifest = dict(source="SIDD sRGB validation blocks", n_blocks=len(ids), id_hash=h,
                    started=time.strftime("%Y-%m-%d %H:%M:%S"), stage=a.stage, stages={})
    if a.stage in ("descriptors", "all"):
        stage_descriptors(cache, ids, h, sidd.noisy, noisy_psnr)
        manifest["stages"]["descriptors"] = "done"
    if a.stage in ("classical", "all"):
        au = stage_models(SE, sidd, CLASSICAL, cache, a.device, a.batch_size, a.specialist_dir)
        manifest["stages"]["classical"] = au.to_dict("records")
    if a.stage in ("neural", "all"):
        au = stage_models(SE, sidd, SPECIALISTS + GENERAL, cache, a.device, a.batch_size,
                          a.specialist_dir)
        manifest["stages"]["neural"] = au.to_dict("records")

    done = [m for m in ALL_MODELS
            if os.path.exists(os.path.join(cache, f"metrics_{m}_{h}.npz"))]
    manifest.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), models_done=done,
                    models_missing=[m for m in ALL_MODELS if m not in done])
    with open(os.path.join(cache, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2, default=str)
    log(f"models cached: {len(done)}/{len(ALL_MODELS)}; missing: {manifest['models_missing']}")


if __name__ == "__main__":
    main()
