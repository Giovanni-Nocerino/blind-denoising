"""A corruption the router has never seen: noise followed by JPEG compression, classical pool.

    python tools/jpeg_conditions.py --generate --imagenette <root> [--workers N]
    python tools/jpeg_conditions.py --analyze

POST-FREEZE ANALYSIS, declared as such. Written on 6 November 2026 after the ICLR 2027 reviews
(reviewer eBVG, weakness 2, and reviewer q5fo: noise outside the designed space). The frozen
benchmark, its 14 calibration conditions, the references, the folds and the statistics are not
touched. The new cells are held-out queries only.

THE CONDITIONS, fixed before the first image was generated:

    base noise   gaussian_15, gaussian_25, poisson_30 (three calibration conditions), drawn with the
                 frozen seed of that base cell, seed_of(domain, base condition, image) from
                 src/run_all.py, so the noise realisation is the one already in the benchmark and
                 JPEG is the only difference
    then JPEG    the noisy image rounded to uint8, encoded with PIL at quality 90, 70 and 50,
                 4:2:0 chroma subsampling (subsampling=2), optimize=False, and decoded to float64
    names        <base>+jpeg<Q>, nine conditions

    images       the frozen suite's: the ten ImageNette domains, the first 30 validation files of
                 each in sorted order, centre-cropped to 256 x 256 (src/run_all.load_domain)
    scored       every classical candidate (src/fpcore.build_zoo(fast=True), channel by channel),
                 PSNR against the clean crop; `wavelet` is then excluded as everywhere else
    descriptor   d13_final.z17 on the decoded image, then z13_from_z17(scale="log")

The source photographs are themselves JPEG files, so the clean target already carries one round
of compression. That is true of the whole benchmark and is stated, not corrected.

A reproduction gate runs first: five frozen cells are rebuilt from the images and must match the
frozen PSNR and Z17 to 1e-9, or nothing is generated.

ANALYSIS, per condition and pooled over the nine, leave-one-domain-out exactly as loaders.fold:
references, z-score, condition -> candidate table and calibration-fixed candidate (tv_0.15) from
the nine training domains; the held-out domain's JPEG cells are the queries.

    gain, oracle gap, recovered     routing over calibration-fixed, cell mean, stats.boot
    retrieved                       share of queries whose nearest reference carries the base
                                    condition, and the most retrieved calibration condition
    flagged                         share flagged by the out-of-support score s_out at the
                                    paper's threshold (tools/coverage_flag.py)
    gated gain                      the flag-gated fallback of tools/flag_fallback.py

Writes experiments/jpeg/jpeg_classical.npz (generate) and csv/jpeg_conditions.csv (analyze, with
the matching tables/jpeg_conditions.tex): one row per condition and one for the nine pooled ("all 9").
"""
from __future__ import annotations

import argparse, io, os, sys, time
import numpy as np
import pandas as pd

FINAL = os.path.abspath("..") if os.path.isdir(os.path.join("..", "lib")) else os.getcwd()
os.chdir(FINAL)
sys.path[:0] = [os.path.join(FINAL, "lib"), os.path.join(FINAL, "src"), os.path.join(FINAL, "tools")]

import loaders as L
import d13_final

BASES = ("gaussian_15", "gaussian_25", "poisson_30")
QUALITIES = (90, 70, 50)
CONDITIONS = [(b, q) for b in BASES for q in QUALITIES]
NAMES = [f"{b}+jpeg{q}" for b, q in CONDITIONS]
N_IMG, SIZE = 30, 256
OUT = os.path.join(FINAL, "experiments", "jpeg", "jpeg_classical.npz")
#: The calibration-fixed candidate of each pool in the paper; every fold must agree.
EXPECTED_FIXED = {"classical_11": "tv_0.15", "specialists_14": "M_laplacian_25"}
GATE = [(0, 1, 0), (3, 9, 7), (7, 11, 29), (9, 20, 12), (5, 35, 3)]

t0 = time.time()
def log(m): print(f"[{time.time() - t0:6.1f}s] {m}", flush=True)


# ------------------------------------------------------------------ generation
def load_domain(root, d):
    """src/run_all.load_domain, with the image root passed in."""
    from PIL import Image
    p = os.path.join(root, d, "val")
    if not os.path.isdir(p):
        p = os.path.join(root, d)
    out = []
    for f in sorted(os.listdir(p))[:N_IMG]:
        a = np.asarray(Image.open(os.path.join(p, f)).convert("RGB"), dtype=np.float64)
        h, w = a.shape[:2]; i, j = (h - SIZE) // 2, (w - SIZE) // 2
        out.append(a[i:i + SIZE, j:j + SIZE])
    return np.stack(out)


def seed_of(di, ci, ii):
    """src/run_all.seed_of."""
    return (di * 1_000_003 + ci * 10_007 + ii * 101) % (2 ** 32)


def psnr(a, b):
    e = np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)
    return 100.0 if e < 1e-12 else 10 * np.log10(255.0 ** 2 / e)


def jpeg(y, q):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(np.clip(np.rint(y), 0, 255).astype(np.uint8), "RGB").save(
        buf, format="JPEG", quality=int(q), subsampling=2, optimize=False)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"), dtype=np.float64)


def _zoo():
    import fpcore as F
    return F.build_zoo(fast=True)


def gate(root, D):
    import rgbnoise
    zoo = _zoo(); names = list(zoo)
    res = L.read_pickle(os.path.join(L.RAW, "discrete", "res_uniform.pkl"))
    if list(res["zoo_classical"]) != names:
        raise RuntimeError("the classical zoo differs from the frozen one")
    for di, ci, ii in GATE:
        im = load_domain(root, D["domains"][di])[ii]
        y = rgbnoise.apply_rgb(im, D["conds"][ci], np.random.default_rng(seed_of(di, ci, ii)))
        dz = np.abs(d13_final.z17(y) - D["Z17"][di, ci, ii]).max()
        ps = np.array([psnr(im, np.stack([zoo[n](y[..., c]) for c in range(3)], -1)) for n in names])
        dp = np.abs(ps - res["P_classical"][di, ci, ii]).max()
        if dz > 1e-9 or dp > 1e-9:
            raise RuntimeError(f"gate failed at {(di, ci, ii)}: dZ17 {dz:.2e}, dPSNR {dp:.2e}")
    log(f"reproduction gate passed on {len(GATE)} frozen cells")
    return names


def corrupt(im, di, ci, ii, q):
    """One declared cell: the frozen base-noise draw of (domain di, base condition ci, image ii),
    then JPEG at quality q. The single definition used by generation and by the GPU scoring."""
    import rgbnoise, fpcore as F
    y = rgbnoise.apply_rgb(im, F.COND_NAMES[ci], np.random.default_rng(seed_of(di, ci, ii)))
    return jpeg(y, q)


def _work(job):
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    di, root, d, conds = job
    zoo = _zoo(); names = list(zoo)
    imgs = load_domain(root, d)
    P = np.empty((len(CONDITIONS), N_IMG, len(names))); Z = np.empty((len(CONDITIONS), N_IMG, 17))
    for k, (base, q) in enumerate(CONDITIONS):
        ci = conds.index(base)
        for ii, im in enumerate(imgs):
            yj = corrupt(im, di, ci, ii, q)
            Z[k, ii] = d13_final.z17(yj)
            P[k, ii] = [psnr(im, np.stack([zoo[n](yj[..., c]) for c in range(3)], -1)) for n in names]
    return di, P, Z


def generate(root, workers):
    import multiprocessing as mp
    D = L.load_discrete()
    names = gate(root, D)
    nd = len(D["domains"])
    P = np.empty((nd, len(CONDITIONS), N_IMG, len(names))); Z = np.empty((nd, len(CONDITIONS), N_IMG, 17))
    jobs = [(di, root, d, list(D["conds"])) for di, d in enumerate(D["domains"])]
    with mp.Pool(workers) as pool:
        for di, p, z in pool.imap_unordered(_work, jobs):
            P[di], Z[di] = p, z
            log(f"domain {D['domains'][di]} done")
    if not (np.isfinite(P).all() and np.isfinite(Z).all()):
        raise RuntimeError("non-finite values in the generated tensors")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(OUT, P=P, Z17=Z, names=np.array(names), conditions=np.array(NAMES),
                        domains=np.array(D["domains"]), qualities=np.array([q for _, q in CONDITIONS]),
                        bases=np.array([b for b, _ in CONDITIONS]))
    log(f"wrote {os.path.relpath(OUT, FINAL)}  P {P.shape}  Z17 {Z.shape}")


# ------------------------------------------------------------------ analysis
def analyze(out_npz=OUT, names=NAMES, conditions=CONDITIONS, csv_name="jpeg_conditions",
            param="quality", pool="classical_11", p_npz=None):
    """Route the generated cells with the frozen references. Shared with
    tools/poisson_gaussian_conditions.py, which passes its own conditions, and with
    tools/specialists_new_conditions.py, which passes pool="specialists_14" and the PSNR tensor
    scored on GPU (p_npz). The descriptor always comes from out_npz."""
    import stats as S
    import coverage_flag as CF
    D = L.load_discrete()
    z = np.load(out_npz, allow_pickle=True)
    if [str(x) for x in z["domains"]] != list(D["domains"]) or [str(x) for x in z["conditions"]] != list(names):
        raise RuntimeError("the generated tensor is indexed differently from the declared conditions")
    zp = z if p_npz is None else np.load(p_npz, allow_pickle=True)
    if p_npz is not None and ([str(x) for x in zp["domains"]] != list(D["domains"])
                              or [str(x) for x in zp["conditions"]] != list(names)):
        raise RuntimeError(f"{p_npz} is indexed differently from the declared conditions")
    keep, kept = L._keep_columns([str(x) for x in zp["names"]])
    if kept != list(D["P"][pool][1]):
        raise RuntimeError(f"the scored candidates differ from the frozen {pool} pool")
    Pj = np.asarray(zp["P"], float)[..., keep]                        # (dom, cond, img, K)
    Zj = d13_final.z13_from_z17(np.asarray(z["Z17"], float), D["scale"])
    nd, nc, ni = Pj.shape[:3]
    lib_names = [D["conds"][i] for i in D["lib"]]
    base_idx = np.array([lib_names.index(b) for b, _ in conditions])

    seen, _ = CF.scores(D)
    thr = float(np.percentile(seen["s_out"], 99))

    fixed = np.empty((nd, nc, ni)); routed = np.empty_like(fixed); oracle = np.empty_like(fixed)
    near = np.empty((nd, nc, ni), int); s_out = np.empty_like(fixed)
    for td in range(nd):
        f = L.fold(D, pool, td)
        Q = (Zj[td].reshape(-1, Zj.shape[-1]) - f["mu"]) / f["sd"]
        d2 = ((Q[:, None] - f["refs"][None]) ** 2).sum(-1)
        nc_ = f["ref_cond"][d2.argmin(1)]
        hard = f["best_for_lib"][nc_].reshape(nc, ni)
        Pq = Pj[td]
        fixed[td] = Pq[..., f["fixed"]]
        routed[td] = np.take_along_axis(Pq, hard[..., None], -1)[..., 0]
        oracle[td] = Pq.max(-1)
        near[td] = nc_.reshape(nc, ni)
        lab = np.repeat(np.arange(len(D["lib"])), (nd - 1) * ni)
        fits = CF.qda_fit(f["refs"], lab, len(D["lib"]))
        s_out[td] = (-CF.qda_ll(Q, fits).max(1)).reshape(nc, ni)
        if f["fixed_name"] != EXPECTED_FIXED[pool]:
            raise RuntimeError(f"fold {td}: calibration-fixed is {f['fixed_name']}, "
                               f"expected {EXPECTED_FIXED[pool]}")
    flag = s_out > thr
    gated = np.where(flag, fixed, routed)

    T = lambda x: x.transpose(0, 2, 1)                                # (dom, img, cond)
    A = np.stack([T(routed - fixed), T(gated - fixed), T(oracle - fixed)], -1)
    rows = []
    for k, name in enumerate(list(names) + [f"all {nc}"]):
        sl = slice(k, k + 1) if k < nc else slice(None)
        pt, dr = S.boot(A[:, :, sl])
        lo, hi = S.ci(dr[:, 0]); glo, ghi = S.ci(dr[:, 1]); dlo, dhi = S.ci(dr[:, 1] - dr[:, 0])
        nr = near[:, sl]
        top = np.bincount(nr.ravel(), minlength=len(lib_names))
        rows.append(dict(
            condition=name, base=conditions[k][0] if k < nc else "", **{param: conditions[k][1] if k < nc else 0},
            fixed=float(fixed[:, sl].mean()), routed=float(routed[:, sl].mean()), oracle=float(oracle[:, sl].mean()),
            gain=float(pt[0]), lo=lo, hi=hi, oracle_gap=float(pt[2]),
            recovered=float(pt[0] / pt[2]) if pt[2] > 0 else float("nan"),
            retrieved_base=float((nr == base_idx[sl][None, :, None]).mean()),
            top_retrieved=lib_names[int(top.argmax())], top_retrieved_share=float(top.max() / top.sum()),
            flagged=float(flag[:, sl].mean()),
            gated_gain=float(pt[1]), gated_lo=glo, gated_hi=ghi,
            gated_vs_routed=float(pt[1] - pt[0]), gated_vs_routed_lo=dlo, gated_vs_routed_hi=dhi))
        log(f"{name:20s} gain {pt[0]:+.3f} [{lo:+.3f}, {hi:+.3f}]  gap {pt[2]:.3f}  "
            f"base retrieved {rows[-1]['retrieved_base']:.2f}  top {rows[-1]['top_retrieved']} "
            f"({rows[-1]['top_retrieved_share']:.2f})  flagged {rows[-1]['flagged']:.2f}  gated {pt[1]:+.3f}")

    best = pd.DataFrame([dict(condition=names[k], candidate=kept[j], psnr=float(Pj[:, k, :, j].mean()))
                         for k in range(nc) for j in range(len(kept))])
    best = best.loc[best.groupby("condition").psnr.idxmax()].rename(
        columns={"candidate": "best_fixed_candidate", "psnr": "best_fixed_psnr"})
    out = pd.DataFrame(rows).merge(best, on="condition", how="left")
    S.write(out, csv_name)
    log(f"wrote csv/{csv_name}.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--imagenette", help="root holding the ten ImageNette domain folders")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    if a.generate:
        if not a.imagenette:
            ap.error("--generate needs --imagenette")
        generate(a.imagenette, a.workers)
    if a.analyze:
        analyze()
