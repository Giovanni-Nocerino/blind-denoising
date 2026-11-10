"""Score the General-purpose and Hybrid pools on the JPEG and Poisson-Gaussian cells (GPU), then route.

    python tools/general_new_conditions.py score --imagenette <root> --suites jpeg,pg [--device cuda]
    python tools/general_new_conditions.py score ... --check-only     # the two gates, no scoring
    python tools/general_new_conditions.py analyze

POST-FREEZE ANALYSIS, declared as such. Written on 7 November 2026, to complete the four-pool
picture on the held-out conditions of tools/jpeg_conditions.py and
tools/poisson_gaussian_conditions.py, which so far cover the Classical pool (CPU) and the v2
Specialists (tools/specialists_new_conditions.py). The conditions, images and descriptors are those
already generated; this script adds only the PSNR of the learned public checkpoints.

WHAT IS SCORED. The Hybrid pool is the General-purpose pool, six classical operators and four
further members; its classical and General-purpose columns are bit-identical to those pools on the
frozen benchmark (checked before this script was written). The GPU therefore scores twelve
candidates once, and `analyze` assembles both pools from them and from the classical tensor:

    General-purpose   S_DRUNet_s15/s25/s50, S_SCUNet_real, S_SwinIR, S_PromptIR,
                      S_Restormer_gau, S_Restormer_real          (deepinv 0.4.2 checkpoints)
    Hybrid extras     S_SwinIR_s25, S_SwinIR_s50, S_NAFNet_SIDD_w32 (GPU), adaptive_median_w7 (CPU)
    Hybrid S_SwinIR_s15 is S_SwinIR under another label (bit-identical on the frozen benchmark).

The eight General-purpose models are constructed and applied exactly as src/run_all.build_neural
and run_all.apply_neural construct and apply them (the constructor table and the apply function are
copied below, since run_all imports a module this repository does not ship). The four extras come
from the complementary toolbox, as experiments/sidd/sidd_hybrid_extras_eval.py builds them; its two
modules and its weight cache are outside this repository: point ZOO_SRC_EXTRA and
COMPLEMENTARY_CACHE at them. Compute nodes have no network, so TORCH_HOME and HF_HOME must hold the
public checkpoints already.

TWO GATES run before anything is scored, and the run stops if either fails:

    inputs    every new cell of the requested suites is rebuilt with the corrupt() of its generating
              script and denoised by gauss_s1.2; its PSNR must equal the generated tensor to 1e-9
    networks  three frozen cells (30 images each) are rebuilt and scored by the twelve candidates;
              the PSNR must match the frozen Hybrid tensor to within 0.10 dB per image and 0.01 dB
              on average. The frozen General-purpose scores were produced on Apple MPS, and an
              earlier CUDA rescoring of these pools (the NIQE run) differed from them by up to
              0.047 dB per image, which is why the tolerance is not that of the specialists.

Resumable: one file per (suite, domain) under experiments/general_new_conditions/cache, skipped if
present and consistent. Writes experiments/jpeg/jpeg_general_gpu.npz and
experiments/poisson_gaussian/pg_general_gpu.npz (score); `analyze` writes the assembled pool tensors
next to them and csv/{jpeg,poisson_gaussian}_conditions_{general,hybrid}.csv with tables/*.tex.
"""
from __future__ import annotations

import argparse, os, sys, time
from pathlib import Path
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jpeg_conditions as J                                    # sets the working directory and paths
import specialists_new_conditions as SN

import loaders as L

GPU_NAMES = ("S_DRUNet_s15", "S_DRUNet_s25", "S_DRUNet_s50", "S_SCUNet_real", "S_SwinIR", "S_PromptIR",
             "S_Restormer_gau", "S_Restormer_real", "S_SwinIR_s25", "S_SwinIR_s50", "S_NAFNet_SIDD_w32",
             "adaptive_median_w7")
ALIAS = {"S_SwinIR_s15": "S_SwinIR"}                            # Hybrid label -> scored column
NET_TOL_MAX, NET_TOL_MEAN = 0.10, 0.01
CACHE = os.path.join(J.FINAL, "experiments", "general_new_conditions", "cache")
GPU_OUT = {"jpeg": os.path.join(J.FINAL, "experiments", "jpeg", "jpeg_general_gpu.npz"),
           "pg": os.path.join(J.FINAL, "experiments", "poisson_gaussian", "pg_general_gpu.npz")}
POOL_OUT = {(s, p): GPU_OUT[s].replace("_general_gpu.npz", f"_{tag}.npz")
            for s in GPU_OUT for p, tag in (("sota_8", "general"), ("mixed_best_18", "hybrid"))}
CSV_TAG = {"sota_8": "general", "mixed_best_18": "hybrid"}


# ------------------------------------------------------------------ models
def apply_neural(model, sig, scale, y, dev):
    """src/run_all.apply_neural."""
    import torch
    t = torch.tensor(y / 255., dtype=torch.float32).permute(2, 0, 1)[None].to(dev)
    with torch.no_grad():
        o = model(t, sig / scale) if sig is not None else model(t)
    return np.clip(o[0].permute(1, 2, 0).cpu().numpy() * 255., 0, 255)


def extra_paths():
    src = os.environ.get("ZOO_SRC_EXTRA"); cache = os.environ.get("COMPLEMENTARY_CACHE")
    if not src or not os.path.isfile(os.path.join(src, "complementary_toolbox.py")):
        raise SystemExit("set ZOO_SRC_EXTRA to the folder holding complementary_toolbox.py")
    if not cache or not os.path.isdir(cache) or not os.listdir(cache):
        raise SystemExit("set COMPLEMENTARY_CACHE to the complementary toolbox weight cache")
    if src not in sys.path:
        sys.path.append(src)                                   # appended: this repository's modules win
    return Path(cache) / sorted(os.listdir(cache))[-1]


def build(dev):
    """The twelve candidates, in GPU_NAMES order, as f(noisy HxWx3 in 0..255) -> estimate."""
    import deepinv.models as M
    SPEC = [("S_DRUNet_s15", lambda: M.DRUNet(pretrained="download"), 15),        # run_all.build_neural
            ("S_DRUNet_s25", lambda: M.DRUNet(pretrained="download"), 25),
            ("S_DRUNet_s50", lambda: M.DRUNet(pretrained="download"), 50),
            ("S_SCUNet_real", lambda: M.SCUNet(pretrained="download"), None),
            ("S_SwinIR", lambda: M.SwinIR(pretrained="download"), None),
            ("S_PromptIR", lambda: M.PromptIR(pretrained="download"), None),
            ("S_Restormer_gau", lambda: M.Restormer(pretrained="denoising"), None),
            ("S_Restormer_real", lambda: M.Restormer(pretrained="denoising_real"), None)]
    shared, fns = {}, {}
    for name, ctor, sig in SPEC:
        key = name.rsplit("_s", 1)[0] if "_s" in name and name[-1].isdigit() else name
        if key not in shared:
            shared[key] = ctor().to(dev).eval()
        fns[name] = (lambda y, m=shared[key], s=sig: apply_neural(m, s, 255., y, dev))
    weights = extra_paths()
    import complementary_toolbox as CT
    import nafnet_official as NO
    for lvl, nm in ((25, "S_SwinIR_s25"), (50, "S_SwinIR_s50")):
        m, _ = CT._build_swinir(lvl, dev, weights)
        fns[nm] = (lambda y, m=m: apply_neural(m, None, 255., y, dev))
    naf = NO.load_sidd_width32(
        NO.download_official_checkpoint(weights / "weights" / NO.SIDD_WIDTH32_FILENAME), dev)
    fns["S_NAFNet_SIDD_w32"] = (lambda y: apply_neural(naf, None, 255., y, dev))
    w = CT.ComplementaryConfig().adaptive_max_window
    fns["adaptive_median_w7"] = (lambda y: np.clip(CT.adaptive_median_rgb(np.asarray(y, float), w), 0, 255))
    missing = [n for n in GPU_NAMES if n not in fns]
    if missing:
        raise SystemExit("could not build: " + ", ".join(missing))
    return [fns[n] for n in GPU_NAMES]


def score_images(fns, imgs, noisy):
    P = np.empty((len(imgs), len(fns)))
    for i, (im, y) in enumerate(zip(imgs, noisy)):
        for j, f in enumerate(fns):
            o = np.clip(np.asarray(f(y), float), 0, 255)
            if o.shape != im.shape or not np.isfinite(o).all():
                raise RuntimeError(f"{GPU_NAMES[j]} produced an invalid output")
            P[i, j] = J.psnr(im, o)
    return P


def frozen_reference(D):
    """(10, 40, 30, 12) frozen PSNR of the twelve candidates, from the Hybrid tensor."""
    P, names = D["P"]["mixed_best_18"]
    inv = {v: k for k, v in ALIAS.items()}
    return np.stack([P[..., names.index(inv.get(n, n))] for n in GPU_NAMES], -1)


# ------------------------------------------------------------------ scoring
def score(a):
    import torch, rgbnoise
    J.log(f"torch {torch.__version__}, device {a.device}")
    D = L.load_discrete()
    conds = list(D["conds"])
    suites = [s.strip() for s in a.suites.split(",")]
    imgs = {di: J.load_domain(a.imagenette, d) for di, d in enumerate(D["domains"])}

    # ---- gate 1: this machine builds the same cells as the generating run
    check = J._zoo()[SN.CHECK_CANDIDATE]
    for key in suites:
        s = SN.SUITES[key]; worst = 0.0
        g = np.load(s["gen"], allow_pickle=True)
        ref = np.asarray(g["P"], float)[..., [str(x) for x in g["names"]].index(SN.CHECK_CANDIDATE)]
        for di in imgs:
            for k, (base, p) in enumerate(s["conditions"]):
                ci = conds.index(base)
                for ii, im in enumerate(imgs[di]):
                    y = s["mod"].corrupt(im, di, ci, ii, p)
                    v = J.psnr(im, np.stack([check(y[..., c]) for c in range(3)], -1))
                    worst = max(worst, abs(v - ref[di, k, ii]))
        if worst > 1e-9:
            raise SystemExit(f"input gate failed on {key}: max |dPSNR| {worst:.3e}")
        J.log(f"input gate passed on {key}: max |dPSNR| {worst:.1e}")

    fns = build(a.device)
    J.log(f"{len(fns)} candidates built")

    # ---- gate 2: the candidates reproduce the frozen Hybrid tensor
    Ref = frozen_reference(D)
    diffs = []
    for di, cname in SN.NET_GATE:
        ci = conds.index(cname)
        noisy = [rgbnoise.apply_rgb(im, cname, np.random.default_rng(J.seed_of(di, ci, ii)))
                 for ii, im in enumerate(imgs[di])]
        diffs.append(np.abs(score_images(fns, imgs[di], noisy) - Ref[di, ci]))
    dd = np.stack(diffs)                                                  # (3, 30, 12)
    per = {n: float(dd[..., j].max()) for j, n in enumerate(GPU_NAMES)}
    J.log("network gate, max |dPSNR| per candidate: " + ", ".join(f"{n} {v:.3f}" for n, v in per.items()))
    if dd.max() > NET_TOL_MAX or dd.mean() > NET_TOL_MEAN:
        raise SystemExit(f"network gate failed: max {dd.max():.4f} dB (tol {NET_TOL_MAX}), "
                         f"mean {dd.mean():.5f} dB (tol {NET_TOL_MEAN})")
    J.log(f"network gate passed: max {dd.max():.4f} dB, mean {dd.mean():.5f} dB")
    if a.check_only:
        return

    os.makedirs(CACHE, exist_ok=True)
    for key in suites:
        s = SN.SUITES[key]; nc = len(s["conditions"])
        P = np.empty((len(imgs), nc, J.N_IMG, len(GPU_NAMES)))
        for di, dname in enumerate(D["domains"]):
            cp = os.path.join(CACHE, f"{key}_{dname}.npz")
            if os.path.exists(cp):
                c = np.load(cp, allow_pickle=True)
                if ([str(x) for x in c["names"]] == list(GPU_NAMES) and [str(x) for x in c["conditions"]] == list(s["names"])
                        and c["P"].shape == (nc, J.N_IMG, len(GPU_NAMES)) and np.isfinite(c["P"]).all()):
                    P[di] = c["P"]; J.log(f"{key}: {dname} cached"); continue
                raise SystemExit(f"{cp} is inconsistent; move it away deliberately before resuming")
            t0 = time.time()
            for k, (base, p) in enumerate(s["conditions"]):
                ci = conds.index(base)
                noisy = [s["mod"].corrupt(im, di, ci, ii, p) for ii, im in enumerate(imgs[di])]
                P[di, k] = score_images(fns, imgs[di], noisy)
            tmp = cp.replace(".npz", ".tmp.npz")
            np.savez_compressed(tmp, P=P[di], names=np.array(GPU_NAMES), conditions=np.array(s["names"]))
            os.replace(tmp, cp)
            J.log(f"{key}: {dname} done in {(time.time() - t0) / 60:.1f} min, mean {P[di].mean():.2f} dB")
        tmp = GPU_OUT[key].replace(".npz", ".tmp.npz")
        np.savez_compressed(tmp, P=P, names=np.array(GPU_NAMES), conditions=np.array(s["names"]),
                            domains=np.array(D["domains"]), torch=torch.__version__, device=a.device,
                            gate_max=dd.max(), gate_mean=dd.mean())
        os.replace(tmp, GPU_OUT[key])
        J.log(f"wrote {os.path.relpath(GPU_OUT[key], J.FINAL)}  P {P.shape}")


# ------------------------------------------------------------------ analysis
def assemble(D, key):
    """Write the General-purpose and Hybrid tensors of one suite from the GPU and classical tensors."""
    s = SN.SUITES[key]
    g = np.load(GPU_OUT[key], allow_pickle=True)
    c = np.load(s["gen"], allow_pickle=True)
    for t in (g, c):
        if [str(x) for x in t["domains"]] != list(D["domains"]) or [str(x) for x in t["conditions"]] != list(s["names"]):
            raise RuntimeError(f"{key}: a tensor is indexed differently from the declared conditions")
    gn = [str(x) for x in g["names"]]; cn = [str(x) for x in c["names"]]
    Pg, Pc = np.asarray(g["P"], float), np.asarray(c["P"], float)
    hyb = [str(x) for x in L.read_pickle(os.path.join(L.RAW, "discrete", "complementary_benchmark.pkl"))["model_names"]]

    def col(n):
        n = ALIAS.get(n, n)
        return Pg[..., gn.index(n)] if n in gn else Pc[..., cn.index(n)]

    for pool, names in (("sota_8", list(D["P"]["sota_8"][1])), ("mixed_best_18", hyb)):
        np.savez_compressed(POOL_OUT[(key, pool)], P=np.stack([col(n) for n in names], -1),
                            names=np.array(names), conditions=g["conditions"], domains=g["domains"])
    return s


def analyze():
    J.EXPECTED_FIXED.update({"sota_8": "S_SCUNet_real", "mixed_best_18": "S_SCUNet_real"})
    D = L.load_discrete()
    for key in GPU_OUT:
        if not os.path.exists(GPU_OUT[key]):
            J.log(f"{key}: {os.path.relpath(GPU_OUT[key], J.FINAL)} missing, skipped"); continue
        s = assemble(D, key)
        for pool in ("sota_8", "mixed_best_18"):
            J.analyze(out_npz=s["gen"], names=s["names"], conditions=s["conditions"],
                      csv_name=f"{s['csv'].replace('_specialists', '')}_{CSV_TAG[pool]}",
                      param=s["param"], pool=pool, p_npz=POOL_OUT[(key, pool)])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sc = sub.add_parser("score")
    sc.add_argument("--imagenette", required=True, help="root holding the ten ImageNette domain folders")
    sc.add_argument("--suites", default="jpeg,pg")
    sc.add_argument("--device", default="cuda")
    sc.add_argument("--check-only", action="store_true")
    sub.add_parser("analyze")
    a = ap.parse_args()
    if a.cmd == "score":
        score(a)
    else:
        analyze()
