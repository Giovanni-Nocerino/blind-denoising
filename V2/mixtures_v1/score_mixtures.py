#!/usr/bin/env python3
"""Score the 36 candidates on the journal mixture benchmark (GPU), with NIQE, CLIP-IQA+ and SURE.

POST-FREEZE (journal version). Reads only the frozen files written by `mixture_design.py freeze`.

    python score_mixtures.py gate  --require-cuda            # reproduce frozen parametric PSNR
    python score_mixtures.py score --require-cuda [--domains 0-4]
    python score_mixtures.py report                          # assemble, CPU, seconds

GATE. Ten parametric cells (one per family, level 3) are regenerated from their stored parameters
and crops and denoised by all 36 candidates; every PSNR must match the frozen tensors (b2v3 for 22,
specialists v2 for 14) within --gate-tol. If one candidate is built differently from the frozen
runs (checkpoint, version, device), the run stops before scoring anything.

SCORE. Work is grouped by (pair, domain): 450 groups of 30 photographs, one file each under
results/groups/. Every regenerated cell is checked against its frozen fingerprint first. A group
already on disk is validated and skipped, so a job killed by the wall clock is resumed by
resubmitting the same command. `--domains` splits the work across two jobs.

Per cell and candidate: PSNR; NIQE and CLIP-IQA+ of the output (pyiqa); Monte-Carlo SURE with one
extra forward pass on a perturbed input and the noise level from the Donoho MAD rule (the
estimator validated in specialists_v2/niqe_v2.py). NR scores of the noisy input are kept too.
The descriptor is never computed here: it is computed afterwards on CPU from the same cells.
"""
from __future__ import annotations
import argparse, json, os, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mixture_design as MD                                         # noqa: E402  (sets sys.path)
from train_specialists import device, load_models, denoise_batch, psnr_np  # noqa: E402
from niqe_v2 import (build_metrics, score_metric, sigma_mad, mc_divergence,  # noqa: E402
                     sure_from, _complementary_paths)

RESULTS = Path(os.environ.get("MIX_RESULTS", HERE / "results")).expanduser()
GROUPS = RESULTS / "groups"
METRICS_DEFAULT = "niqe,clipiqa+"
SURE_SEED = 20261129
CLASSICAL = MD.UNION36[:10]


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


# ------------------------------------------------------------------ the 36 candidates
def build_union(dev, which=None, threads=8):
    """{name: apply}, apply: (N,H,W,3) in 0..255 -> (N,H,W,3) clipped, in the frozen manner:
    classical per channel, specialists through denoise_batch, public networks one image at a time
    through run_all.apply_neural."""
    import fpcore as F
    want = [n for n in MD.UNION36 if which is None or n in which]
    fns = {}
    pool = ThreadPoolExecutor(threads)

    def per_image(f):
        return lambda x: np.stack(list(pool.map(f, [np.asarray(im, float) for im in x])))

    if any(n in want for n in CLASSICAL):
        zoo = F.build_zoo(fast=True)
        for n in CLASSICAL:
            fns[n] = per_image(lambda im, f=zoo[n]: np.clip(np.stack([f(im[..., c])
                                                                      for c in range(3)], -1), 0, 255))
    if any(n.startswith("M_") for n in want):
        models, names = load_models(dev)
        for m, n in zip(models, names):
            fns[n] = (lambda x, m=m: denoise_batch(m, x, dev, 16))
    public = [n for n in want if n.startswith("S_")] + (["adaptive_median_w7"]
                                                         if "adaptive_median_w7" in want else [])
    if public:
        import run_all
        zoo_n = run_all.build_neural(dev) if any(n in want for n in MD.UNION36[25:33]) else {}
        for n in MD.UNION36[25:33]:
            if n in want:
                if n not in zoo_n:
                    raise SystemExit(f"{n} could not be built; the weights must be in TORCH_HOME/"
                                     f"HF_HOME (compute nodes have no network)")
                model, sig, scale = zoo_n[n]
                fns[n] = (lambda x, m=model, s=sig, sc=scale: np.stack(
                    [run_all.apply_neural(m, s, sc, im, dev) for im in np.asarray(x, float)]))
        extras = {"S_SwinIR_s25", "S_SwinIR_s50", "S_NAFNet_SIDD_w32", "adaptive_median_w7"}
        if extras & set(want):
            _, weights = _complementary_paths()
            import complementary_toolbox as CT
            for lvl, nm in ((25, "S_SwinIR_s25"), (50, "S_SwinIR_s50")):
                if nm in want:
                    m, _ = CT._build_swinir(lvl, dev, weights)
                    fns[nm] = (lambda x, m=m: np.stack([run_all.apply_neural(m, None, 255., im, dev)
                                                        for im in np.asarray(x, float)]))
            if "S_NAFNet_SIDD_w32" in want:
                import nafnet_official as NO
                naf = NO.load_sidd_width32(NO.download_official_checkpoint(
                    weights / "weights" / NO.SIDD_WIDTH32_FILENAME), dev)
                fns["S_NAFNet_SIDD_w32"] = (lambda x: np.stack(
                    [run_all.apply_neural(naf, None, 255., im, dev) for im in np.asarray(x, float)]))
            if "adaptive_median_w7" in want:
                w = CT.ComplementaryConfig().adaptive_max_window
                fns["adaptive_median_w7"] = per_image(
                    lambda im: np.clip(CT.adaptive_median_rgb(im, w), 0, 255))
    missing = [n for n in want if n not in fns]
    if missing:
        raise SystemExit(f"candidates not built: {missing}")
    return want, [fns[n] for n in want]


def parse_domains(s):
    if not s:
        return None
    out = set()
    for part in s.split(","):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def group_file(group):
    return GROUPS / (re.sub(r"[^A-Za-z0-9_.+-]", "_", group) + ".npz")


# ------------------------------------------------------------------ stage: gate
def stage_gate(args):
    from noisefp import b2v3_design as D
    dev = device(args.require_cuda)
    MD.components()
    idx, crops, _ = MD.load_crops()
    gate = json.load(open(MD.GATE))
    names, fns = build_union(dev, args.candidates.split(",") if args.candidates else None, args.threads)
    worst, bad = {}, []
    for g in gate:
        r = dict(g["row"]); r["noise_seed"] = int(r["noise_seed"])
        D.register_conditions([r])
        clean = crops[idx[f"{r['domain_name']}/{r['image_id']}"]].astype(np.float64)
        y = D.noisy_of(r, clean)
        for n, f in zip(names, fns):
            got = psnr_np(clean, f(y[None])[0])
            d = abs(got - g["expected"][n])
            worst[n] = max(worst.get(n, 0.0), d)
            if d > args.gate_tol:
                bad.append(f"{r['condition_id']} {r['domain_name']} {n}: {got:.3f} vs "
                           f"{g['expected'][n]:.3f}")
    for n in names:
        log(f"  gate {n:20s} max |dPSNR| {worst[n]:.4f} dB")
    if bad:
        for b in bad:
            log("  FAIL " + b)
        raise SystemExit(f"gate failed on {len(bad)} cell-candidate pairs (tolerance "
                         f"{args.gate_tol} dB): the candidates are not the frozen ones")
    log(f"gate passed: {len(gate)} parametric cells x {len(names)} candidates within "
        f"{args.gate_tol} dB")


# ------------------------------------------------------------------ stage: score
def valid_group(path, sub, names, metrics):
    try:
        z = np.load(path, allow_pickle=False)
        return ([str(k) for k in z["row_keys"]] == [r["row_key"] for r in sub]
                and [str(n) for n in z["names"]] == list(names)
                and str(z["manifest_sha256"]) == MD.MANIFEST_SHA.read_text().strip()
                and all(f"S_{m}" in z.files for m in metrics)
                and np.isfinite(z["P"]).all())
    except Exception:
        return False


def stage_score(args):
    dev = device(args.require_cuda)
    rows = MD.load_manifest(); comps = MD.components(); idx, crops, _ = MD.load_crops()
    keep = parse_domains(args.domains)
    G = [(g, sub) for g, sub in MD.groups(rows).items() if keep is None or sub[0]["domain"] in keep]
    names, fns = build_union(dev, args.candidates.split(",") if args.candidates else None, args.threads)
    metric_names = [m for m in args.metrics.split(",") if m]
    GROUPS.mkdir(parents=True, exist_ok=True)
    todo = []
    for g, sub in G:
        p = group_file(g)
        if p.exists():
            if valid_group(p, sub, names, metric_names + ["sure"]):
                continue
            raise SystemExit(f"{p} exists but does not match the manifest or candidates; move it "
                             f"away deliberately before resuming")
        todo.append((g, sub))
    n_valid = len(G) - len(todo)
    if args.limit:
        todo = todo[:args.limit]
    log(f"{n_valid} of {len(G)} groups already scored; {len(todo)} to run on {dev}; "
        f"{len(names)} candidates; metrics {metric_names} + sure")
    if not todo:
        return
    nr_dev = dev if dev.type == "cuda" else "cpu"
    metrics, lower = build_metrics(metric_names, nr_dev) if metric_names else ({}, {})
    if sorted(metrics) != sorted(metric_names):           # build_metrics skips what it cannot build
        raise SystemExit(f"metrics requested {metric_names}, built {sorted(metrics)}: refusing to "
                         f"score with a different set (weights missing from TORCH_HOME?)")
    t_all = time.time()
    for n_done, (g, sub) in enumerate(todo, 1):
        t0 = time.time()
        clean, noisy = MD.generate_group(sub, comps, idx, crops, verify=True)
        n, K = len(sub), len(names)
        P = np.empty((n, K)); S = {m: np.empty((n, K)) for m in list(metrics) + ["sure"]}
        T = np.zeros(K)
        sig = np.array([sigma_mad(y) for y in noisy])
        Sn = {m: score_metric(metrics[m], noisy, nr_dev, args.nr_batch) for m in metrics}
        gi = int(sub[0]["domain"]) * 1000 + MD.PAIRS.index((sub[0]["fam_a"], sub[0]["fam_b"]))
        for k, (nm, f) in enumerate(zip(names, fns)):
            ts = time.time()
            den = f(noisy)
            if den.shape != noisy.shape or not np.isfinite(den).all():
                raise SystemExit(f"{nm} produced an invalid output on {g}")
            P[:, k] = [psnr_np(c, o) for c, o in zip(clean, den)]
            for m, M in metrics.items():
                S[m][:, k] = score_metric(M, den, nr_dev, args.nr_batch)
            div = mc_divergence(f, noisy, den, args.sure_eps, SURE_SEED + 100 * gi + k)
            S["sure"][:, k] = sure_from(noisy, den, div, sig)
            T[k] = time.time() - ts
        for m, v in list(S.items()) + [(f"noisy {k}", v) for k, v in Sn.items()] + [("sigma", sig)]:
            if not np.isfinite(v).all():
                raise SystemExit(f"{g}: non-finite {m}")
        out = group_file(g)
        tmp = out.with_suffix(".tmp.npz")
        np.savez(tmp, row_keys=np.array([r["row_key"] for r in sub]), names=np.array(names),
                 P=P, sigma_mad=sig, seconds=T, metrics=np.array(list(S)),
                 lower_better=np.array([lower.get(m, True) for m in S]),
                 manifest_sha256=np.array(MD.MANIFEST_SHA.read_text().strip()),
                 **{f"S_{m}": v for m, v in S.items()}, **{f"Snoisy_{m}": v for m, v in Sn.items()})
        os.replace(tmp, out)
        el = time.time() - t_all
        log(f"{n_done}/{len(todo)} {g}: {time.time() - t0:.0f}s, oracle {P.max(1).mean():.2f} dB; "
            f"eta {el / n_done * (len(todo) - n_done) / 3600:.1f} h")


# ------------------------------------------------------------------ stage: report
def stage_report(args):
    rows = MD.load_manifest()
    G = MD.groups(rows)
    have = [g for g in G if group_file(g).exists()]
    log(f"{len(have)} of {len(G)} groups on disk")
    if len(have) < len(G):
        return
    parts = [np.load(group_file(g)) for g in G]
    names = [str(n) for n in parts[0]["names"]]
    metrics = [str(m) for m in parts[0]["metrics"]]
    out = dict(row_keys=np.concatenate([p["row_keys"] for p in parts]), names=np.array(names),
               P=np.concatenate([p["P"] for p in parts]),
               sigma_mad=np.concatenate([p["sigma_mad"] for p in parts]),
               metrics=np.array(metrics), lower_better=parts[0]["lower_better"],
               manifest_sha256=parts[0]["manifest_sha256"])
    for m in metrics:
        out[f"S_{m}"] = np.concatenate([p[f"S_{m}"] for p in parts])
    for k in parts[0].files:
        if k.startswith("Snoisy_"):
            out[k] = np.concatenate([p[k] for p in parts])
    if [str(k) for k in out["row_keys"]] != [r["row_key"] for r in rows]:
        raise SystemExit("assembled rows are not in manifest order")
    dest = RESULTS / "mixtures_scores36.npz"
    np.savez_compressed(dest, **out)
    P = out["P"]
    log(f"wrote {dest}: {P.shape}; mean oracle {P.max(1).mean():.2f} dB, best overall "
        f"{names[int(P.mean(0).argmax())]} {P.mean(0).max():.2f} dB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["gate", "score", "report"])
    ap.add_argument("--require-cuda", action="store_true")
    ap.add_argument("--domains", default="", help="e.g. 0-4 or 5-9; default all ten")
    ap.add_argument("--candidates", default="", help="comma list, for smoke tests only")
    ap.add_argument("--metrics", default=METRICS_DEFAULT)
    ap.add_argument("--gate-tol", type=float, default=0.05)
    ap.add_argument("--sure-eps", type=float, default=1.0)
    ap.add_argument("--nr-batch", type=int, default=15)
    ap.add_argument("--limit", type=int, default=0, help="groups to run; smoke tests only")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)),
                    help="threads for the classical operators (one image per thread)")
    a = ap.parse_args()
    if a.candidates and a.stage == "score" and (not a.limit or "MIX_RESULTS" not in os.environ):
        raise SystemExit("--candidates is for smoke tests: give --limit and set MIX_RESULTS to a "
                         "scratch dir, so a partial pool never lands in results/groups")
    {"gate": stage_gate, "score": stage_score, "report": stage_report}[a.stage](a)


if __name__ == "__main__":
    main()
