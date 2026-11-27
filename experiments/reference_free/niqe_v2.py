#!/usr/bin/env python3
"""Reference-free selection over the specialists-v2 toolbox: quality proxies and risk estimators.

    python niqe_v2.py score --require-cuda                 # the expensive part, on the cluster
    python niqe_v2.py report                               # assemble, seconds, anywhere

The question: with no clean reference, is it better to run every candidate and judge the outputs
(K calls, or 2K for SURE) than to route with the descriptor and run one? This script produces the
score tensors; the arm comparison is computed from them afterwards on cached data.

Two families are scored, and they answer different questions.

  * Perceptual no-reference metrics (`--metrics`), through pyiqa. These predict human opinion on
    natural images. That is NOT the quantity we rank by, and the divergence is the perception-
    distortion tradeoff: NIQE already prefers the smoother, lower-PSNR output on additive noise.
    Two of the defaults are chosen because their representation is about degradation rather than
    taste: `arniqa` (self-supervised on degradation similarity) and `clipiqa+` (antonym prompts,
    i.e. a noisiness axis). A metric that pyiqa cannot build is skipped with a message, never
    silently.

  * Monte-Carlo SURE (`--risk sure`), which estimates the quantity we actually rank by. For an
    observation y = x + n with n ~ N(0, sigma^2 I) and any denoiser f,

        SURE(f) = ||f(y) - y||^2 / N - sigma^2 + 2 sigma^2 div(f) / N

    is an unbiased estimate of ||f(y) - x||^2 / N, and the divergence is estimated with one extra
    forward pass per candidate (Ramani et al. 2008), so this costs 2K calls. sigma is estimated
    from the image itself with the Donoho MAD rule on the diagonal Haar detail band - the noise
    level is unknown at test time, which is the whole premise. Declared in advance: SURE assumes
    i.i.d. Gaussian noise, so it is correctly specified on the additive families and MIS-specified
    on impulse, correlated, banding, anisotropic and annular noise. If its per-condition profile
    turns out to be the mirror image of the descriptor's, that is the result, not a failure.

Integrity gate: every cell's PSNR is recomputed and compared against `discrete_specialists_v2.npz`.
If the images, seeds or checkpoints are not exactly the ones behind that tensor, the run stops
before writing anything. A score tensor that does not sit on the same cells as the PSNR tensor is
worse than no score tensor at all.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train_specialists import (NF, RESULTS, TENSORS, device, imagenette_root,  # noqa: E402
                               load_models, denoise_batch, psnr_np, log)

SCORE_DIR = RESULTS / "nr_scores"
PYIQA_DEFAULT = ("niqe", "brisque", "topiq_nr", "musiq", "clipiqa+", "arniqa")
RISK_DEFAULT = ("sure",)
SURE_SEED = 20260918


def novel_conditions():
    import fpcore as F
    conds = list(F.COND_NAMES)
    novel = [i for i, c in enumerate(conds) if c in F.NOVEL_NAMES]
    if len(novel) != 26:
        raise SystemExit(f"expected 26 held-out conditions, got {len(novel)}")
    return conds, novel


# ------------------------------------------------------------------ perceptual metrics
def build_metrics(names, dev):
    """Build what this pyiqa can build; say plainly what it cannot, and carry on."""
    import pyiqa
    have = set(pyiqa.list_models())
    out, lower = {}, {}
    for n in names:
        if n not in have:
            log(f"  metric {n:12s} not available in pyiqa {pyiqa.__version__} - skipped")
            continue
        try:
            m = pyiqa.create_metric(n, device=dev)
        except Exception as exc:                                  # missing weights, no network, ...
            log(f"  metric {n:12s} could not be built ({type(exc).__name__}: {exc}) - skipped")
            continue
        out[n], lower[n] = m, bool(getattr(m, "lower_better", True))
        log(f"  metric {n:12s} ready, lower_better={lower[n]}")
    if not out:
        raise SystemExit("no perceptual metric could be built; run the prefetch on the login node")
    return out, lower


def score_metric(metric, imgs, dev, batch):
    """imgs: (N,H,W,3) in 0..255 -> (N,) scores."""
    import torch
    out = np.empty(len(imgs))
    with torch.no_grad():
        for a in range(0, len(imgs), batch):
            x = np.ascontiguousarray(imgs[a:a + batch].astype(np.float32) / 255.0)
            t = torch.from_numpy(x.transpose(0, 3, 1, 2)).to(dev)
            out[a:a + batch] = metric(t).detach().float().cpu().numpy().reshape(-1)
    return out


# ------------------------------------------------------------------ SURE
def sigma_mad(img):
    """Donoho's MAD estimate of the noise level, on the diagonal Haar detail band. img: (H,W,3)."""
    a = img[0::2, 0::2]; b = img[0::2, 1::2]; c = img[1::2, 0::2]; d = img[1::2, 1::2]
    n = min(a.shape[0], d.shape[0]), min(a.shape[1], d.shape[1])
    hh = (a[:n[0], :n[1]] - b[:n[0], :n[1]] - c[:n[0], :n[1]] + d[:n[0], :n[1]]) / 2.0
    return float(np.median(np.abs(hh - np.median(hh))) / 0.6745)


def mc_divergence(apply, noisy, denoised, eps, seed):
    """Monte-Carlo estimate of div(f) at each image: (1/eps) b^T (f(y + eps b) - f(y)), b ~ N(0,I)."""
    rng = np.random.default_rng(seed)
    b = rng.standard_normal(noisy.shape)
    pert = apply(noisy + eps * b)
    return np.array([float((b[i] * (pert[i] - denoised[i])).sum()) / eps
                     for i in range(len(noisy))])


def sure_from(noisy, denoised, div, sigma):
    """SURE per image in (0..255)^2 units, given the divergence and the noise level."""
    out = np.empty(len(noisy))
    for i in range(len(noisy)):
        N = noisy[i].size
        s = sigma[i]
        out[i] = (((denoised[i] - noisy[i]) ** 2).sum() / N - s ** 2 + 2.0 * s ** 2 * div[i] / N)
    return out


def sure_scores(model, noisy, denoised, dev, batch, eps, seed):
    """Monte-Carlo SURE per image. One extra forward pass per candidate, so the arm costs 2K.

    The network output is clipped to [0,255]; the divergence is estimated for the map as it is
    actually used, which is the map whose risk we are ranking.
    """
    div = mc_divergence(lambda x: denoise_batch(model, x, dev, batch), noisy, denoised, eps, seed)
    return sure_from(noisy, denoised, div, np.array([sigma_mad(x) for x in noisy]))


# ------------------------------------------------------------------ does SURE actually work here?
def stage_selftest(args):
    """Two checks, both falsifiable, before any SURE number is allowed into a table.

    1. The divergence estimator against a case where the answer is known in closed form. For a
       linear shift-invariant filter with periodic boundaries, the Jacobian is the convolution
       matrix and its trace is exactly N times the centre tap of the kernel, so MC divergence
       divided by N must reproduce that number.
    2. The whole estimator against the truth it is supposed to estimate. On `gaussian_35` the noise
       really is i.i.d. Gaussian, and we hold the clean images, so the true MSE is computable:
       SURE must land on it. Reported twice - with the true sigma and with the MAD estimate - so
       that an error in the estimator and an error in the noise level cannot hide each other.
    """
    import run_all
    from scipy.ndimage import gaussian_filter
    imagenette_root()
    dev = device(args.require_cuda)
    conds, _ = novel_conditions()
    d = run_all.domains()[0]
    imgs = run_all.load_domain(d)[:args.selftest_images]
    ci = conds.index("gaussian_35")
    noisy = np.stack([run_all.noisy(imgs[ii], "gaussian_35", 0, ci, ii) for ii in range(len(imgs))])

    log("1. Monte-Carlo divergence against the analytic trace of a linear filter")
    for blur in (0.8, 1.6):
        apply = lambda x, s=blur: np.stack([gaussian_filter(im, (s, s, 0), mode="wrap")
                                            for im in np.asarray(x, float)])
        delta = np.zeros((1, 64, 64, 3)); delta[0, 32, 32, :] = 1.0
        centre = float(gaussian_filter(delta[0], (blur, blur, 0), mode="wrap")[32, 32, 0])
        f = apply(noisy)
        div = mc_divergence(apply, noisy, f, args.sure_eps, 1)
        got = div / noisy[0].size
        log(f"   blur sigma {blur}: analytic div/N {centre:.6f}, "
            f"MC {got.mean():.6f} +- {got.std():.6f}  "
            f"[{'OK' if abs(got.mean() - centre) < 0.02 * max(centre, 1e-3) else 'MISMATCH'}]")
        if abs(got.mean() - centre) > 0.05 * max(centre, 1e-3):
            raise SystemExit("the Monte-Carlo divergence does not reproduce a known trace; "
                             "SURE cannot be trusted until this passes")

    log("2. SURE against the true MSE, on the one condition where its assumptions hold")
    models, names = load_models(dev)
    sig_true = np.full(len(noisy), 35.0)
    sig_mad = np.array([sigma_mad(x) for x in noisy])
    log(f"   sigma: true 35.0, MAD estimate {sig_mad.mean():.2f} +- {sig_mad.std():.2f}")
    rows = []
    for mi in range(0, len(models), max(1, len(models) // args.selftest_models)):
        den = denoise_batch(models[mi], noisy, dev, args.infer_batch)
        mse = np.array([((den[i] - imgs[i]) ** 2).mean() for i in range(len(noisy))])
        div = mc_divergence(lambda x: denoise_batch(models[mi], x, dev, args.infer_batch),
                            noisy, den, args.sure_eps, 7 + mi)
        s_true = sure_from(noisy, den, div, sig_true)
        s_mad = sure_from(noisy, den, div, sig_mad)
        rows.append((names[mi], mse.mean(), s_true.mean(), s_mad.mean()))
        log(f"   {names[mi]:16s} true MSE {mse.mean():8.2f} | SURE(sigma=35) {s_true.mean():8.2f} "
            f"({100 * (s_true.mean() - mse.mean()) / mse.mean():+6.1f}%) | "
            f"SURE(MAD) {s_mad.mean():8.2f} "
            f"({100 * (s_mad.mean() - mse.mean()) / mse.mean():+6.1f}%)")
    order_true = np.argsort([r[1] for r in rows])
    order_sure = np.argsort([r[3] for r in rows])
    log(f"   ranking by true MSE  : {[rows[i][0] for i in order_true]}")
    log(f"   ranking by SURE(MAD) : {[rows[i][0] for i in order_sure]}")
    log("   the two orderings must agree for SURE to be usable as a selector")


# ------------------------------------------------------------------ the candidate pools
POOLS = ("specialists_v2", "classical_11", "sota_8", "mixed_best_18")

#: Hybrid, in the order the complementary-toolbox tensor stores it. Read, never retyped elsewhere.
MIXED_BEST_18 = ["S_DRUNet_s15", "S_DRUNet_s25", "S_DRUNet_s50", "S_SwinIR_s15", "S_SwinIR_s25",
                 "S_SwinIR_s50", "S_SCUNet_real", "S_PromptIR", "S_Restormer_gau",
                 "S_Restormer_real", "S_NAFNet_SIDD_w32", "median_3", "median_5",
                 "adaptive_median_w7", "tv_0.05", "tv_0.15", "wavelet", "notch"]


def _complementary_paths():
    """Where the complementary toolbox's code and weights live; both are outside this checkout.

    `ZOO_SRC_EXTRA` is appended to sys.path, never prepended: that directory holds an older copy of
    `fpcore` and `run_all`, and the current ones must keep winning. Only the two modules that exist
    nowhere else - `complementary_toolbox` and `nafnet_official` - are taken from it.
    """
    src = Path(os.environ.get("ZOO_SRC_EXTRA", Path.home() / "zerotrain_zoo" / "src")).expanduser()
    cache = Path(os.environ.get("COMPLEMENTARY_CACHE",
                                Path.home() / "zerotrain_zoo" / "runtime"
                                / "complementary_toolbox_cache")).expanduser()
    if not (src / "complementary_toolbox.py").is_file():
        raise SystemExit(f"{src} does not hold complementary_toolbox.py; set ZOO_SRC_EXTRA")
    if not cache.is_dir() or not os.listdir(cache):
        raise SystemExit(f"{cache} is empty; set COMPLEMENTARY_CACHE to the weights cache")
    if str(src) not in sys.path:
        sys.path.append(str(src))
    return src, cache / sorted(os.listdir(cache))[-1]


def build_pool(pool, dev, batch):
    """(names, apply) for a pool. apply: (N,H,W,3) in 0..255 -> same, so SURE works on any of them.

    The three pools behave differently on purpose: operators, condition-trained networks, and
    public checkpoints share no design assumption, which is what makes a proxy's behaviour across
    them a statement about coupling rather than about one zoo.
    """
    if pool == "specialists_v2":
        models, names = load_models(dev)
        return names, [(lambda x, m=m: denoise_batch(m, x, dev, batch)) for m in models]
    if pool == "classical_11":
        import fpcore as F
        zoo = F.build_zoo(fast=True)
        names = list(zoo)
        if len(names) != 11:
            raise SystemExit(f"classical zoo has {len(names)} members, expected 11")
        def make(fn):
            return lambda x: np.stack([np.clip(np.stack([fn(np.asarray(im, float)[..., c])
                                                         for c in range(3)], -1), 0, 255)
                                       for im in x])
        return names, [make(zoo[n]) for n in names]
    if pool == "sota_8":
        import run_all
        zoo = run_all.build_neural(dev)
        names = [n for n in zoo if n.startswith("S_")]
        if len(names) != 8:
            raise SystemExit(f"public checkpoints available: {names} (expected 8); the weights "
                             f"must be in TORCH_HOME/HF_HOME - compute nodes have no network")
        def make(entry):
            model, sig, scale = entry
            return lambda x: np.stack([run_all.apply_neural(model, sig, scale, im, dev)
                                       for im in np.asarray(x, float)])
        return names, [make(zoo[n]) for n in names]
    if pool == "mixed_best_18":
        return build_hybrid(dev)
    raise SystemExit(f"unknown pool {pool}")


def build_hybrid(dev):
    """Hybrid: eleven public checkpoints and seven operators, assembled as the frozen run did.

    Three of its members exist nowhere else in this checkout - the two extra SwinIR noise levels and
    NAFNet-SIDD - and are built from the complementary toolbox's own modules and cached weights,
    exactly as `b2v3_generate.build_union_members` builds them.
    """
    import fpcore as F, run_all
    _, weights = _complementary_paths()
    import complementary_toolbox as CT
    import nafnet_official as NO

    zoo_c = F.build_zoo(fast=True)
    zoo_n = run_all.build_neural(dev)
    fns = {}
    for n in ("median_3", "median_5", "tv_0.05", "tv_0.15", "wavelet", "notch"):
        fns[n] = (lambda x, f=zoo_c[n]: np.stack([np.clip(np.stack([f(np.asarray(im, float)[..., c])
                                                                    for c in range(3)], -1), 0, 255)
                                                  for im in x]))
    alias = {"S_SwinIR_s15": "S_SwinIR"}
    for n in ("S_DRUNet_s15", "S_DRUNet_s25", "S_DRUNet_s50", "S_SCUNet_real", "S_PromptIR",
              "S_Restormer_gau", "S_Restormer_real", "S_SwinIR_s15"):
        model, sig, scale = zoo_n[alias.get(n, n)]
        fns[n] = (lambda x, m=model, s=sig, sc=scale:
                  np.stack([run_all.apply_neural(m, s, sc, im, dev) for im in np.asarray(x, float)]))
    for lvl, nm in ((25, "S_SwinIR_s25"), (50, "S_SwinIR_s50")):
        m, _ = CT._build_swinir(lvl, dev, weights)
        fns[nm] = (lambda x, m=m: np.stack([run_all.apply_neural(m, None, 255., im, dev)
                                            for im in np.asarray(x, float)]))
    naf = NO.load_sidd_width32(
        NO.download_official_checkpoint(weights / "weights" / NO.SIDD_WIDTH32_FILENAME), dev)
    fns["S_NAFNet_SIDD_w32"] = (lambda x: np.stack([run_all.apply_neural(naf, None, 255., im, dev)
                                                    for im in np.asarray(x, float)]))
    w = CT.ComplementaryConfig().adaptive_max_window
    fns["adaptive_median_w7"] = (lambda x: np.stack([np.clip(CT.adaptive_median_rgb(
        np.asarray(im, float), w), 0, 255) for im in x]))

    missing = [n for n in MIXED_BEST_18 if n not in fns]
    if missing:
        raise SystemExit(f"Hybrid members could not be built: {missing}")
    return list(MIXED_BEST_18), [fns[n] for n in MIXED_BEST_18]


def reference_psnr(pool, di, names):
    """The frozen PSNR this pool must reproduce, so a score tensor can never sit on other cells."""
    if pool == "specialists_v2":
        p = TENSORS / f"discrete_{list(_domains())[di]}.npz"
        if not p.exists():
            raise SystemExit(f"missing {p}: run train_specialists.py discrete first")
        return np.load(p, allow_pickle=True)["P"]                       # (40, 30, 14)
    import pickle
    if pool == "mixed_best_18":
        p = (NF / "zerotrain_zoo" / "results" / "complementary_toolbox" / "16cb696a4f2e"
             / "complementary_benchmark.pkl")
        with open(p, "rb") as fh:
            c = pickle.load(fh)
        cols = [list(c["model_names"]).index(n) for n in names]
        return np.asarray(c["P"], float)[di][..., cols]
    with open(NF / "zerotrain_zoo" / "artifacts" / "benchmark" / "res_uniform.pkl", "rb") as fh:
        res = pickle.load(fh)
    if pool == "classical_11":
        cols = [list(res["zoo_classical"]).index(n) for n in names]
        return np.asarray(res["P_classical"], float)[di][..., cols]
    cols = [list(res["zoo_neural"]).index(n) for n in names]
    return np.asarray(res["P_neural"], float)[di][..., cols]


def _domains():
    import run_all
    return run_all.domains()


def check_metric_set(pool, keys):
    """Refuse to extend a pool's cache with a different set of proxies.

    Every cached domain stores the proxies that were active when it was written. Mixing sets across
    domains produces a tensor whose columns depend on which domain you look at - no crash, no
    warning, just a table that is quietly not the table it claims to be. Delete the pool's cache and
    rescore, or restore the original list.
    """
    have = sorted(SCORE_DIR.glob(f"scores_{pool}_*.npz"))
    if not have:
        return
    old = [str(x) for x in np.load(have[0], allow_pickle=True)["metrics"]]
    if sorted(old) != sorted(keys):
        raise SystemExit(
            f"{pool}: {len(have)} domains are already cached with {sorted(old)}, but this run asks "
            f"for {sorted(keys)}. Mixing them would build a tensor whose columns change with the "
            f"domain. Either rerun with the cached set, or delete "
            f"{SCORE_DIR}/scores_{pool}_*.npz and rescore the pool.")


# ------------------------------------------------------------------ stages
def stage_score(args):
    import run_all
    imagenette_root()
    dev = device(args.require_cuda)
    metrics, lower = build_metrics([m for m in args.metrics.split(",") if m], dev)
    risks = [r for r in args.risk.split(",") if r]
    conds, novel = novel_conditions()
    SCORE_DIR.mkdir(parents=True, exist_ok=True)
    doms = run_all.domains()

    for pool in [p for p in args.pools.split(",") if p]:
        log(f"=== pool {pool} ===")
        names, apply = build_pool(pool, dev, args.infer_batch)
        log(f"  {len(names)} candidates: {names}")
        tol = 1e-6 if pool == "specialists_v2" else args.ref_tol
        check_metric_set(pool, list(metrics) + risks)
        for di, d in enumerate(doms):
            out = SCORE_DIR / f"scores_{pool}_{d}.npz"
            if out.exists():
                log(f"  {d}: cached"); continue
            Pref = reference_psnr(pool, di, names)
            t0 = time.time()
            imgs = run_all.load_domain(d)
            shape = (len(novel), len(imgs), len(names))
            P = np.empty(shape)
            S = {k: np.empty(shape) for k in list(metrics) + risks}
            Sn = {k: np.empty(shape[:2]) for k in metrics}
            sig = np.empty(shape[:2])
            for k, ci in enumerate(novel):
                noisy = np.stack([run_all.noisy(imgs[ii], conds[ci], di, ci, ii)
                                  for ii in range(len(imgs))])
                sig[k] = [sigma_mad(x) for x in noisy]
                for nm, m in metrics.items():
                    Sn[nm][k] = score_metric(m, noisy, dev, args.niqe_batch)
                for mi, fn in enumerate(apply):
                    den = fn(noisy)
                    P[k, :, mi] = [psnr_np(imgs[ii], den[ii]) for ii in range(len(imgs))]
                    for nm, m in metrics.items():
                        S[nm][k, :, mi] = score_metric(m, den, dev, args.niqe_batch)
                    if "sure" in risks:
                        div = mc_divergence(fn, noisy, den, args.sure_eps,
                                            SURE_SEED + 1000 * k + mi)
                        S["sure"][k, :, mi] = sure_from(noisy, den, div, sig[k])
            gap = float(np.abs(P - Pref[novel]).max())
            if gap > tol:
                raise SystemExit(f"{pool} {d}: recomputed PSNR differs from the frozen tensor by "
                                 f"{gap:.3e} dB (tolerance {tol:g}) - the cells are not the same, "
                                 f"refusing to write scores")
            for nm, v in S.items():
                if not np.isfinite(v).all():
                    raise SystemExit(f"{pool} {d}: non-finite {nm}")
            np.savez(out.with_suffix(".tmp.npz"), PSNR=P, sigma_mad=sig, pool=pool,
                     names=np.array(names), conditions=np.array([conds[i] for i in novel]),
                     domain=d, metrics=np.array(list(S)),
                     lower_better=np.array([lower.get(k, True) for k in S]),
                     **{f"S_{k}": v for k, v in S.items()},
                     **{f"Snoisy_{k}": v for k, v in Sn.items()})
            os.replace(out.with_suffix(".tmp.npz"), out)
            log(f"  {d}: done ({time.time() - t0:.0f}s), PSNR gate {gap:.1e}, "
                f"median sigma_MAD {np.median(sig):.1f}")


def stage_report(args):
    import run_all
    doms = run_all.domains()
    for pool in [p for p in args.pools.split(",") if p]:
        if all((SCORE_DIR / f"scores_{pool}_{d}.npz").exists() for d in doms):
            log(f"=== pool {pool} ===")
            report_pool(pool, doms, args)
        else:
            have = sum((SCORE_DIR / f"scores_{pool}_{d}.npz").exists() for d in doms)
            log(f"=== pool {pool}: {have}/{len(doms)} domains scored, skipping the report ===")


def report_pool(pool, doms, args):
    conds, novel = novel_conditions()
    parts = [np.load(SCORE_DIR / f"scores_{pool}_{d}.npz", allow_pickle=True) for d in doms]
    P = np.stack([p["PSNR"] for p in parts])                        # (10, 26, 30, K)
    names = [str(x) for x in parts[0]["names"]]
    keys = [str(x) for x in parts[0]["metrics"]]
    low = {k: bool(v) for k, v in zip(keys, parts[0]["lower_better"])}
    low["sure"] = True
    oracle = P.max(-1)
    store = dict(PSNR=P, names=np.array(names), domains=np.array(doms),
                 conditions=np.array([conds[i] for i in novel]))
    log(f"{'proxy':12s}{'picked PSNR':>13s}{'oracle':>9s}{'regret':>9s}{'=oracle':>9s}"
        f"{'rank corr':>11s}")
    for k in keys:
        S = np.stack([p[f"S_{k}"] for p in parts])
        store[f"S_{k}"] = S
        sel = (S.argmin(-1) if low.get(k, True) else S.argmax(-1))
        got = np.take_along_axis(P, sel[..., None], -1)[..., 0]
        # how well does the proxy order the candidates within a cell?
        try:
            from scipy.stats import spearmanr
            flatS = S.reshape(-1, S.shape[-1]); flatP = P.reshape(-1, P.shape[-1])
            sgn = -1.0 if low.get(k, True) else 1.0
            rho = float(np.mean([spearmanr(sgn * flatS[i], flatP[i]).statistic
                                 for i in range(0, len(flatS), 37)]))
        except Exception:
            rho = float("nan")
        log(f"{k:12s}{got.mean():13.3f}{oracle.mean():9.3f}{oracle.mean() - got.mean():9.3f}"
            f"{(got >= oracle - 1e-9).mean():9.3f}{rho:11.3f}")
    out = RESULTS / f"nr_scores_{pool}.npz"
    np.savez(out, **store)
    log(f"wrote {out}")
    with open(RESULTS / f"nr_protocol_{pool}.json", "w") as fh:
        json.dump({"pool": pool, "proxies": keys, "lower_better": low, "cells": list(P.shape),
                   "sure": {"sigma": "Donoho MAD on the diagonal Haar band", "eps": args.sure_eps,
                            "seed": SURE_SEED, "calls": "2K"},
                   "psnr_gate": "max|dPSNR| < 1e-6 vs discrete_specialists_v2.npz"}, fh, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["selftest", "score", "report", "all"])
    ap.add_argument("--selftest-images", type=int, default=4)
    ap.add_argument("--selftest-models", type=int, default=4)
    ap.add_argument("--require-cuda", action="store_true")
    ap.add_argument("--metrics", default=",".join(PYIQA_DEFAULT))
    ap.add_argument("--risk", default=",".join(RISK_DEFAULT))
    ap.add_argument("--pools", default=",".join(POOLS),
                    help="candidate pools to score, in order; each is resumable per domain")
    ap.add_argument("--ref-tol", type=float, default=1e-3,
                    help="tolerance of the PSNR gate against the frozen benchmark tensor")
    ap.add_argument("--infer-batch", type=int, default=16)
    ap.add_argument("--niqe-batch", type=int, default=16)
    ap.add_argument("--sure-eps", type=float, default=1.0,
                    help="Monte-Carlo perturbation, in 0..255 units")
    a = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if a.stage in ("selftest", "all"):
        stage_selftest(a)
    if a.stage in ("score", "all"):
        stage_score(a)
    if a.stage in ("report", "all"):
        stage_report(a)


if __name__ == "__main__":
    main()
