"""JPEG compression alone, on clean photographs: a corruption with no noise at all.

    python tools/jpeg_clean.py generate --imagenette <root> [--workers N]      # classical pool, CPU
    python tools/jpeg_clean.py score --imagenette <root> --specialists <dir> [--device cuda]
    python tools/jpeg_clean.py score ... --check-only                           # the gates only
    python tools/jpeg_clean.py analyze

POST-FREEZE ANALYSIS, declared as such. Written on 8 November 2026 for reviewer q5fo, question 3
("compression noise (for example JPEG artifacts)"). tools/jpeg_conditions.py compresses images that
already carry a calibration noise; here the clean photograph is compressed and nothing else, so
the only corruption is the codec's. The frozen benchmark, its 14 calibration conditions, the
references, the folds and the statistics are not touched; the new cells are held-out queries only.

THE CONDITIONS, fixed before the first image was generated:

    images       the frozen suite's: the ten ImageNette domains, the first 30 validation files of
                 each in sorted order, centre-cropped to 256 x 256 (jpeg_conditions.load_domain)
    corruption   the clean crop encoded with PIL at quality 90, 70, 50, 30 and 10, 4:2:0 chroma
                 subsampling, optimize=False, decoded to float64 (jpeg_conditions.jpeg); names
                 jpeg<Q>. Deterministic: no random draw is involved
    scored       every candidate of the four pools, PSNR against the clean crop. Classical here
                 (CPU); the v2 specialists and the twelve network candidates of the
                 General-purpose and Hybrid pools by `score` (GPU)
    descriptor   d13_final.z17 on the decoded image, then z13_from_z17(scale="log")

The source photographs are themselves JPEG files, so the clean target already carries one round of
compression, as everywhere in the benchmark.

ANALYSIS, leave-one-domain-out exactly as loaders.fold (references, z-score, table and
calibration-fixed candidate from the nine training domains; the held-out domain's cells are the
queries), per condition and pooled over the five:

    gain, oracle gap, recovered     routing over calibration-fixed, cell mean, stats.boot
    input                           PSNR of the decoded image itself, denoised by nothing. Not a
                                    candidate of any pool; reported because on mild compression
                                    every candidate may lower the PSNR
    distance                        median distance from a query to its nearest reference, in the
                                    fold's z-scored space; the same number for the held-out images
                                    of the 14 calibration conditions and of the 26 withheld ones is
                                    reported next to it (Sec. 4.5 reports 0.81, 1.02 and, for SIDD,
                                    3.42)
    retrieved                       most retrieved calibration condition and its share
    flagged, gated                  the out-of-support score s_out at the paper's threshold and the
                                    flag-gated fallback of tools/flag_fallback.py

COVERING, as lib/sidd.py and tools/jpeg_covering.py: clean-JPEG references of the training domains
are appended to the synthetic bank, labelled "JPEG q<Q>" (the quality a JPEG file carries in its
quantisation tables), each label mapped to the candidate with the best mean PSNR on its references;
1-NN on the jointly z-scored bank. Protocols: all five qualities covered; each quality held out in
turn (references from the other four). Baselines: the synthetic calibration-fixed candidate and the
single best candidate on the covered references. CONTROL: the 26 withheld conditions of the frozen
benchmark routed with all five qualities covered, against the published gain.

POOLS: the four of the paper and, once all four are scored, the merged pool of all 36 distinct
candidates (tools/merged_pool.build_union; its columns on the new cells are checked identical
wherever two pools hold the same candidate). The merged pool was added on 8 November 2026, after
the four pools had been analysed.

Statistics: cell mean, paired bootstrap over domains x photographs (lib/stats.boot), 5000 draws,
seed 20260915.

Writes experiments/jpeg_clean/jc_classical.npz (generate), jc_specialists_v2.npz and
jc_general_gpu.npz (score), and csv/jpeg_clean.csv, csv/jpeg_clean_covering.csv,
csv/jpeg_clean_covering_control.csv with the matching tables/*.tex (analyze). Pools whose tensor is
not there yet are skipped.
"""
from __future__ import annotations

import argparse, os, sys, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jpeg_conditions as J                                    # sets the working directory and paths

import loaders as L
import d13_final

QUALITIES = (90, 70, 50, 30, 10)
NAMES = [f"jpeg{q}" for q in QUALITIES]
NC = len(NAMES)
DIR = os.path.join(J.FINAL, "experiments", "jpeg_clean")
OUT = os.path.join(DIR, "jc_classical.npz")
SPEC_OUT = os.path.join(DIR, "jc_specialists_v2.npz")
GPU_OUT = os.path.join(DIR, "jc_general_gpu.npz")
CACHE = os.path.join(DIR, "cache")
POOLS = ("classical_11", "specialists_14", "sota_8", "mixed_best_18")
EXPECTED_FIXED = {"classical_11": "tv_0.15", "specialists_14": "M_laplacian_25",
                  "sota_8": "S_SCUNet_real", "mixed_best_18": "S_SCUNet_real", "union_36": "S_SCUNet_real"}
PUBLISHED_GAIN = {"classical_11": 1.3634517756881428, "specialists_14": 1.5772829581195444,
                  "sota_8": 0.14239858933676872, "mixed_best_18": 0.9857558722818381,
                  "union_36": 1.2017359941194066}
LABEL = {**L.POOL_LABEL, "union_36": "Union (36)"}
log = J.log


def corrupt(im, q):
    """The single definition of a cell, used by generation and by the GPU scoring."""
    return J.jpeg(im, q)


def _check(tensor, D):
    if [str(x) for x in tensor["domains"]] != list(D["domains"]) or [str(x) for x in tensor["conditions"]] != NAMES:
        raise RuntimeError("a clean-JPEG tensor is indexed differently from the declared conditions")


# ------------------------------------------------------------------ generation (classical, CPU)
def _work(job):
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    di, root, d = job
    zoo = J._zoo(); names = list(zoo)
    imgs = J.load_domain(root, d)
    P = np.empty((NC, J.N_IMG, len(names))); Z = np.empty((NC, J.N_IMG, 17)); I = np.empty((NC, J.N_IMG))
    for k, q in enumerate(QUALITIES):
        for ii, im in enumerate(imgs):
            y = corrupt(im, q)
            I[k, ii] = J.psnr(im, y)
            Z[k, ii] = d13_final.z17(y)
            P[k, ii] = [J.psnr(im, np.stack([zoo[n](y[..., c]) for c in range(3)], -1)) for n in names]
    return di, P, Z, I


def generate(root, workers):
    import multiprocessing as mp
    D = L.load_discrete()
    names = J.gate(root, D)                                   # the frozen pipeline is reproduced first
    nd = len(D["domains"])
    P = np.empty((nd, NC, J.N_IMG, len(names))); Z = np.empty((nd, NC, J.N_IMG, 17)); I = np.empty((nd, NC, J.N_IMG))
    with mp.Pool(workers) as pool:
        for di, p, z, i in pool.imap_unordered(_work, [(di, root, d) for di, d in enumerate(D["domains"])]):
            P[di], Z[di], I[di] = p, z, i
            log(f"domain {D['domains'][di]} done")
    if not (np.isfinite(P).all() and np.isfinite(Z).all() and np.isfinite(I).all()):
        raise RuntimeError("non-finite values in the generated tensors")
    os.makedirs(DIR, exist_ok=True)
    np.savez_compressed(OUT, P=P, Z17=Z, input_psnr=I, names=np.array(names), conditions=np.array(NAMES),
                        domains=np.array(D["domains"]), qualities=np.array(QUALITIES))
    log(f"wrote {os.path.relpath(OUT, J.FINAL)}  P {P.shape}  Z17 {Z.shape}")


# ------------------------------------------------------------------ scoring (networks, GPU)
def score(a):
    import torch
    import specialists_new_conditions as SN
    import general_new_conditions as GN
    import rgbnoise
    log(f"torch {torch.__version__}, device {a.device}")
    D = L.load_discrete()
    conds = list(D["conds"])
    imgs = {di: J.load_domain(a.imagenette, d) for di, d in enumerate(D["domains"])}

    # gate 1: this machine builds the cells generated locally
    g = np.load(OUT, allow_pickle=True); _check(g, D)
    ref = np.asarray(g["P"], float)[..., [str(x) for x in g["names"]].index(SN.CHECK_CANDIDATE)]
    check = J._zoo()[SN.CHECK_CANDIDATE]; worst = 0.0
    for di in imgs:
        for k, q in enumerate(QUALITIES):
            for ii, im in enumerate(imgs[di]):
                y = corrupt(im, q)
                worst = max(worst, abs(J.psnr(im, np.stack([check(y[..., c]) for c in range(3)], -1)) - ref[di, k, ii]))
    if worst > 1e-9:
        raise SystemExit(f"input gate failed: max |dPSNR| {worst:.3e}; this machine does not rebuild the cells")
    log(f"input gate passed: max |dPSNR| {worst:.1e}")

    def frozen_cells(di, cname):
        ci = conds.index(cname)
        return ci, np.stack([rgbnoise.apply_rgb(im, cname, np.random.default_rng(J.seed_of(di, ci, ii)))
                             for ii, im in enumerate(imgs[di])])

    # gate 2a: the specialists reproduce raw/specialists_v2
    spec_names = list(D["P"]["specialists_14"][1])
    models = SN.load_models(a.specialists, torch.device(a.device), spec_names)
    worst = 0.0
    for di, cname in SN.NET_GATE:
        ci, noisy = frozen_cells(di, cname)
        Ps = SN.score_all(models, imgs[di], noisy, torch.device(a.device), a.batch)
        worst = max(worst, float(np.abs(Ps - D["P"]["specialists_14"][0][di, ci]).max()))
    if worst > SN.NET_TOL:
        raise SystemExit(f"specialist gate failed: max |dPSNR| {worst:.4f} dB > {SN.NET_TOL}")
    log(f"specialist gate passed: max |dPSNR| {worst:.2e} dB")

    # gate 2b: the twelve network candidates reproduce the frozen Hybrid tensor
    fns = GN.build(a.device)
    Ref = GN.frozen_reference(D); diffs = []
    for di, cname in SN.NET_GATE:
        ci, noisy = frozen_cells(di, cname)
        diffs.append(np.abs(GN.score_images(fns, imgs[di], list(noisy)) - Ref[di, ci]))
    dd = np.stack(diffs)
    if dd.max() > GN.NET_TOL_MAX or dd.mean() > GN.NET_TOL_MEAN:
        raise SystemExit(f"network gate failed: max {dd.max():.4f} dB, mean {dd.mean():.5f} dB")
    log(f"network gate passed: max {dd.max():.4f} dB, mean {dd.mean():.5f} dB")
    if a.check_only:
        return

    os.makedirs(CACHE, exist_ok=True)
    nd = len(imgs)
    Ps = np.empty((nd, NC, J.N_IMG, len(spec_names))); Pg = np.empty((nd, NC, J.N_IMG, len(GN.GPU_NAMES)))
    for di, dname in enumerate(D["domains"]):
        cp = os.path.join(CACHE, f"{dname}.npz")
        if os.path.exists(cp):
            c = np.load(cp, allow_pickle=True)
            if (c["Ps"].shape == Ps[di].shape and c["Pg"].shape == Pg[di].shape
                    and [str(x) for x in c["conditions"]] == NAMES and np.isfinite(c["Ps"]).all()
                    and np.isfinite(c["Pg"]).all()):
                Ps[di], Pg[di] = c["Ps"], c["Pg"]; log(f"{dname} cached"); continue
            raise SystemExit(f"{cp} is inconsistent; move it away deliberately before resuming")
        t0 = time.time()
        for k, q in enumerate(QUALITIES):
            y = np.stack([corrupt(im, q) for im in imgs[di]])
            Ps[di, k] = SN.score_all(models, imgs[di], y, torch.device(a.device), a.batch)
            Pg[di, k] = GN.score_images(fns, imgs[di], list(y))
        tmp = cp.replace(".npz", ".tmp.npz")
        np.savez_compressed(tmp, Ps=Ps[di], Pg=Pg[di], conditions=np.array(NAMES))
        os.replace(tmp, cp)
        log(f"{dname} done in {(time.time() - t0) / 60:.1f} min")
    meta = dict(conditions=np.array(NAMES), domains=np.array(D["domains"]), torch=torch.__version__, device=a.device)
    for path, P, names in ((SPEC_OUT, Ps, spec_names), (GPU_OUT, Pg, list(GN.GPU_NAMES))):
        tmp = path.replace(".npz", ".tmp.npz")
        np.savez_compressed(tmp, P=P, names=np.array(names), **meta)
        os.replace(tmp, path)
        log(f"wrote {os.path.relpath(path, J.FINAL)}  P {P.shape}")


# ------------------------------------------------------------------ analysis
def pool_tensor(D, pool, g):
    """(dom, cond, img, K) PSNR of one pool in the frozen column order, or None if not scored yet."""
    want = list(D["P"][pool][1])
    cn = [str(x) for x in g["names"]]; Pc = np.asarray(g["P"], float)
    if pool == "classical_11":
        return np.stack([Pc[..., cn.index(n)] for n in want], -1)
    if pool == "specialists_14":
        if not os.path.exists(SPEC_OUT):
            return None
        s = np.load(SPEC_OUT, allow_pickle=True); _check(s, D)
        sn = [str(x) for x in s["names"]]
        return np.stack([np.asarray(s["P"], float)[..., sn.index(n)] for n in want], -1)
    if not os.path.exists(GPU_OUT):
        return None
    import general_new_conditions as GN
    t = np.load(GPU_OUT, allow_pickle=True); _check(t, D)
    gn = [str(x) for x in t["names"]]; Pg = np.asarray(t["P"], float)
    col = lambda n: Pg[..., gn.index(GN.ALIAS.get(n, n))] if GN.ALIAS.get(n, n) in gn else Pc[..., cn.index(n)]
    return np.stack([col(n) for n in want], -1)


def _nearest(Q, refs):
    d2 = np.empty((len(Q), len(refs)))
    for i in range(0, len(Q), 512):
        d2[i:i + 512] = ((Q[i:i + 512, None] - refs[None]) ** 2).sum(-1)
    j = d2.argmin(1)
    return j, np.sqrt(d2[np.arange(len(Q)), j])


def route_pool(D, pool, Pj, Zj, I, seen_thr):
    import stats as S
    import coverage_flag as CF
    nd, nc, ni = Pj.shape[:3]
    lib_names = [str(D["conds"][i]) for i in D["lib"]]
    fixed = np.empty((nd, nc, ni)); routed = np.empty_like(fixed); oracle = np.empty_like(fixed)
    near = np.empty((nd, nc, ni), int); dist = np.empty_like(fixed); s_out = np.empty_like(fixed)
    d_cal, d_new = [], []
    for td in range(nd):
        f = L.fold(D, pool, td)
        if f["fixed_name"] != EXPECTED_FIXED[pool]:
            raise RuntimeError(f"{pool} fold {td}: calibration-fixed is {f['fixed_name']}")
        Q = (Zj[td].reshape(-1, Zj.shape[-1]) - f["mu"]) / f["sd"]
        j, dj = _nearest(Q, f["refs"])
        nc_ = f["ref_cond"][j]
        hard = f["best_for_lib"][nc_].reshape(nc, ni)
        fixed[td] = Pj[td][..., f["fixed"]]
        routed[td] = np.take_along_axis(Pj[td], hard[..., None], -1)[..., 0]
        oracle[td] = Pj[td].max(-1)
        near[td] = nc_.reshape(nc, ni); dist[td] = dj.reshape(nc, ni)
        lab = np.repeat(np.arange(len(D["lib"])), (nd - 1) * ni)
        s_out[td] = (-CF.qda_ll(Q, CF.qda_fit(f["refs"], lab, len(D["lib"]))).max(1)).reshape(nc, ni)
        for idx, acc in ((D["lib"], d_cal), (D["novel"], d_new)):
            Qf = (D["Z"][td, idx].reshape(-1, D["Z"].shape[-1]) - f["mu"]) / f["sd"]
            acc.append(_nearest(Qf, f["refs"])[1])
    flag = s_out > seen_thr
    gated = np.where(flag, fixed, routed)
    T = lambda x: x.transpose(0, 2, 1)
    A = np.stack([T(routed - fixed), T(gated - fixed), T(oracle - fixed), T(I - fixed)], -1)
    rows = []
    med_cal, med_new = float(np.median(np.concatenate(d_cal))), float(np.median(np.concatenate(d_new)))
    for k, name in enumerate(NAMES + [f"all {nc}"]):
        sl = slice(k, k + 1) if k < nc else slice(None)
        pt, dr = S.boot(A[:, :, sl])
        lo, hi = S.ci(dr[:, 0]); glo, ghi = S.ci(dr[:, 1])
        top = np.bincount(near[:, sl].ravel(), minlength=len(lib_names))
        rows.append(dict(
            pool=LABEL[pool], condition=name, quality=QUALITIES[k] if k < nc else 0,
            input=float(I[:, sl].mean()), fixed=float(fixed[:, sl].mean()), routed=float(routed[:, sl].mean()),
            oracle=float(oracle[:, sl].mean()), gain=float(pt[0]), lo=lo, hi=hi, oracle_gap=float(pt[2]),
            recovered=float(pt[0] / pt[2]) if pt[2] > 0 else float("nan"),
            input_vs_fixed=float(pt[3]), routed_vs_input=float(pt[0] - pt[3]),
            median_distance=float(np.median(dist[:, sl])), median_distance_calibration=med_cal,
            median_distance_withheld=med_new,
            top_retrieved=lib_names[int(top.argmax())], top_retrieved_share=float(top.max() / top.sum()),
            flagged=float(flag[:, sl].mean()), gated_gain=float(pt[1]), gated_lo=glo, gated_hi=ghi))
        r = rows[-1]
        log(f"{pool:15s} {name:8s} input {r['input']:.2f} fixed {r['fixed']:.2f} routed {r['routed']:.2f} "
            f"oracle {r['oracle']:.2f} | gain {pt[0]:+.3f} [{lo:+.3f}, {hi:+.3f}] gap {pt[2]:.3f} | "
            f"dist {r['median_distance']:.2f} (cal {med_cal:.2f}, withheld {med_new:.2f}) | "
            f"top {r['top_retrieved']} ({r['top_retrieved_share']:.2f}) | flagged {r['flagged']:.2f} gated {pt[1]:+.3f}")
    return rows


def bank(D, pool, td, Pj, Zj, covered):
    """Synthetic references of the training domains plus the covered clean-JPEG cells, with labels
    and the label -> candidate table, all from the training domains (as tools/jpeg_covering.bank)."""
    P = D["P"][pool][0]
    tr = [d for d in range(P.shape[0]) if d != td]
    A = D["Z"][tr][:, D["lib"]]
    R = [A.transpose(1, 0, 2, 3).reshape(-1, A.shape[-1])]
    lib_names = [str(D["conds"][c]) for c in D["lib"]]
    lab = [np.repeat(np.array(lib_names, dtype=object), len(tr) * A.shape[2])]
    perf = P[tr][:, D["lib"]].mean(axis=(0, 2))
    table = {n: int(perf[i].argmax()) for i, n in enumerate(lib_names)}
    if covered:
        R.append(Zj[tr][:, covered].transpose(1, 0, 2, 3).reshape(-1, Zj.shape[-1]))
        lab.append(np.repeat(np.array([f"JPEG q{QUALITIES[k]}" for k in covered], dtype=object),
                             len(tr) * Zj.shape[2]))
        for k in covered:
            table[f"JPEG q{QUALITIES[k]}"] = int(Pj[tr][:, k].mean(axis=(0, 1)).argmax())
    return np.concatenate(R), np.concatenate(lab), table, tr


def cover_pool(D, pool, Pj, Zj):
    import stats as S
    import jpeg_covering as JC
    nd, _, ni, _ = Pj.shape
    names = list(D["P"][pool][1])
    allk = list(range(NC))
    rows = []
    for prot, splits in (("synthetic only", [(allk, [])]), ("all covered", [(allk, allk)]),
                         ("quality out", [([k], [x for x in allk if x != k]) for k in allk])):
        fixed = np.empty((nd, NC, ni)); routed = np.empty_like(fixed); oracle = np.empty_like(fixed)
        jfixed = np.empty_like(fixed); hit = np.zeros((nd, NC, ni), bool); jnames = set()
        for qk, covered in splits:
            for td in range(nd):
                R, lab, table, tr = bank(D, pool, td, Pj, Zj, covered)
                f = L.fold(D, pool, td)
                jf = int(Pj[tr][:, covered or allk].mean(axis=(0, 1, 2)).argmax()); jnames.add(names[jf])
                ch, got = JC.route(Zj[td, qk].reshape(-1, Zj.shape[-1]), R, lab, table)
                Pq = Pj[td, qk]
                routed[td, qk] = np.take_along_axis(Pq, ch.reshape(len(qk), ni)[..., None], -1)[..., 0]
                fixed[td, qk] = Pq[..., f["fixed"]]; jfixed[td, qk] = Pq[..., jf]; oracle[td, qk] = Pq.max(-1)
                hit[td, qk] = np.array([str(g).startswith("JPEG") for g in got]).reshape(len(qk), ni)
        T = lambda x: x.transpose(0, 2, 1)
        pt, dr = S.boot(np.stack([T(routed - fixed), T(routed - jfixed), T(oracle - fixed)], -1))
        rows.append(dict(pool=LABEL[pool], protocol=prot, gain=float(pt[0]),
                         lo=S.ci(dr[:, 0])[0], hi=S.ci(dr[:, 0])[1],
                         gain_vs_jpeg_fixed=float(pt[1]), jpeg_fixed_lo=S.ci(dr[:, 1])[0],
                         jpeg_fixed_hi=S.ci(dr[:, 1])[1], jpeg_fixed=" / ".join(sorted(jnames)),
                         oracle_gap=float(pt[2]), recovered=float(pt[0] / pt[2]) if pt[2] > 0 else float("nan"),
                         retrieves_jpeg_reference=float(hit.mean()),
                         **{f"gain_q{q}": float((routed[:, k] - fixed[:, k]).mean()) for k, q in enumerate(QUALITIES)}))
        r = rows[-1]
        log(f"{pool:15s} {prot:14s} gain {pt[0]:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]  vs best-on-JPEG-refs "
            f"{pt[1]:+.3f} ({r['jpeg_fixed']})  JPEG ref {hit.mean():.2f}")
    return rows


def control(D, pool, Pj, Zj):
    import stats as S
    import jpeg_covering as JC
    P = D["P"][pool][0]
    nd, ni, nov = P.shape[0], P.shape[2], D["novel"]
    fixed = np.empty((nd, len(nov), ni)); routed = {a: np.empty_like(fixed) for a in ("synthetic", "covered")}
    capt = 0.0
    for td in range(nd):
        f = L.fold(D, pool, td)
        Pq = P[td][nov]; fixed[td] = Pq[..., f["fixed"]]
        Q = D["Z"][td, nov].reshape(-1, D["Z"].shape[-1])
        for a, cov in (("synthetic", []), ("covered", list(range(NC)))):
            R, lab, table, _ = bank(D, pool, td, Pj, Zj, cov)
            ch, got = JC.route(Q, R, lab, table)
            if a == "synthetic" and not np.array_equal(ch, f["hard"]):
                raise RuntimeError(f"{pool} fold {td}: the synthetic bank does not reproduce loaders.fold")
            if a == "covered":
                capt += float(np.mean([str(g).startswith("JPEG") for g in got])) / nd
            routed[a][td] = np.take_along_axis(Pq, ch.reshape(len(nov), ni)[..., None], -1)[..., 0]
    T = lambda x: x.transpose(0, 2, 1)
    pt, dr = S.boot(np.stack([T(routed["synthetic"] - fixed), T(routed["covered"] - fixed)], -1))
    if abs(pt[0] - PUBLISHED_GAIN[pool]) > 1e-9:
        raise RuntimeError(f"{pool}: 26-condition gain {pt[0]:.6f}, published {PUBLISHED_GAIN[pool]:.6f}")
    lo, hi = S.ci(dr[:, 1] - dr[:, 0])
    log(f"{pool:15s} control: 26-condition gain {pt[0]:+.3f} -> {pt[1]:+.3f}, change {pt[1] - pt[0]:+.4f} "
        f"[{lo:+.4f}, {hi:+.4f}], captured by JPEG references {capt:.3f}")
    return dict(pool=LABEL[pool], gain_26=float(pt[0]), gain_26_covered=float(pt[1]),
                change=float(pt[1] - pt[0]), change_lo=lo, change_hi=hi, captured_by_jpeg=capt)


def analyze():
    import stats as S
    import coverage_flag as CF
    D = L.load_discrete()
    g = np.load(OUT, allow_pickle=True); _check(g, D)
    Zj = d13_final.z13_from_z17(np.asarray(g["Z17"], float), D["scale"])
    I = np.asarray(g["input_psnr"], float)
    seen, _ = CF.scores(D)
    thr = float(np.percentile(seen["s_out"], 99))
    Pn = {pool: pool_tensor(D, pool, g) for pool in POOLS}
    if all(v is not None for v in Pn.values()):
        import merged_pool as MP
        import merged_pool_new_conditions as MPN
        Pu, un = MP.build_union(D)
        Pn["union_36"] = MPN.union_new(D, Pn, un)
        D = dict(D, P={**D["P"], "union_36": (Pu, un)})
    rows, cov, ctrl = [], [], []
    for pool, Pj in Pn.items():
        if Pj is None:
            log(f"{pool}: not scored yet, skipped"); continue
        rows += route_pool(D, pool, Pj, Zj, I, thr)
        cov += cover_pool(D, pool, Pj, Zj)
        ctrl.append(control(D, pool, Pj, Zj))
    S.write(pd.DataFrame(rows), "jpeg_clean")
    S.write(pd.DataFrame(cov), "jpeg_clean_covering")
    S.write(pd.DataFrame(ctrl), "jpeg_clean_covering_control")
    log("wrote csv/jpeg_clean.csv, csv/jpeg_clean_covering.csv, csv/jpeg_clean_covering_control.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    ge = sub.add_parser("generate")
    ge.add_argument("--imagenette", required=True, help="root holding the ten ImageNette domain folders")
    ge.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    sc = sub.add_parser("score")
    sc.add_argument("--imagenette", required=True)
    sc.add_argument("--specialists", required=True, help="folder holding M_<condition>_v2.pt")
    sc.add_argument("--device", default="cuda")
    sc.add_argument("--batch", type=int, default=30)
    sc.add_argument("--check-only", action="store_true")
    sub.add_parser("analyze")
    a = ap.parse_args()
    {"generate": lambda: generate(a.imagenette, a.workers), "score": lambda: score(a), "analyze": analyze}[a.cmd]()
