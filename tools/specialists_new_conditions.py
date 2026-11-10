"""Score the v2 specialists on the JPEG and Poisson-Gaussian cells (GPU), then route them.

    python tools/specialists_new_conditions.py score --weights <dir> --imagenette <root> [--device cuda]
    python tools/specialists_new_conditions.py score ... --check-only     # the two gates, no scoring
    python tools/specialists_new_conditions.py analyze

POST-FREEZE ANALYSIS, declared as such. Written on 6 November 2026, after the classical pool showed
no headroom on the Poisson-Gaussian cells (0.27 dB) and the JPEG cells could not be judged on a
pool whose best member is a filter. The conditions, images and descriptors are exactly those of
tools/jpeg_conditions.py and tools/poisson_gaussian_conditions.py; this script adds only the PSNR
of the fourteen v2 specialists (DIV2K-trained SimpleUNet checkpoints, src/munet.py), which the
repository does not ship: pass their folder with --weights (files M_<condition>_v2.pt).

Inference mirrors the run that produced raw/specialists_v2/discrete_specialists_v2.npz: float32
input in [0, 1], NCHW, no autocast, output times 255 clipped to [0, 255], PSNR in float64 against
the clean crop.

TWO GATES run before anything is scored, and the run stops if either fails:

    inputs    every new cell is rebuilt with the corrupt() of its generating script and denoised
              by the classical candidate gauss_s1.2; its PSNR must equal the locally generated
              tensor to 1e-9. This is what proves the cluster built the same images (PIL and
              numpy versions differ between the two machines).
    networks  three frozen cells (30 images each) are rebuilt and scored by the fourteen
              specialists; the PSNR must match raw/specialists_v2 to within 0.01 dB.

Writes experiments/jpeg/jpeg_specialists_v2.npz and experiments/poisson_gaussian/pg_specialists_v2.npz
(score), csv/jpeg_conditions_specialists.csv and csv/poisson_gaussian_conditions_specialists.csv
(analyze, with the matching tables/*.tex).
"""
from __future__ import annotations

import argparse, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jpeg_conditions as J                                    # sets the working directory and paths
import poisson_gaussian_conditions as PG

import loaders as L

SUITES = {
    "jpeg": dict(mod=J, conditions=J.CONDITIONS, names=J.NAMES, gen=J.OUT,
                 out=os.path.join(J.FINAL, "experiments", "jpeg", "jpeg_specialists_v2.npz"),
                 csv="jpeg_conditions_specialists", param="quality"),
    "pg": dict(mod=PG, conditions=PG.CONDITIONS, names=PG.NAMES, gen=PG.OUT,
               out=os.path.join(J.FINAL, "experiments", "poisson_gaussian", "pg_specialists_v2.npz"),
               csv="poisson_gaussian_conditions_specialists", param="read_sigma"),
}
NET_GATE = [(0, "gaussian_25"), (3, "sp_5pct"), (7, "banding_p14")]
NET_TOL = 0.01
CHECK_CANDIDATE = "gauss_s1.2"


def load_models(weights, dev, names):
    import munet
    models = []
    for n in names:
        p = os.path.join(weights, f"{n}_v2.pt")
        if not os.path.exists(p):
            raise SystemExit(f"missing {p}")
        m, _ = munet.load(p, dev)
        models.append(m.eval())
    return models


def denoise(model, noisy, dev, batch):
    import torch
    out = np.empty(noisy.shape, dtype=np.float64)
    with torch.no_grad():
        for i in range(0, len(noisy), batch):
            t = torch.as_tensor(np.asarray(noisy[i:i + batch], dtype=np.float32) / 255.0)
            o = model(t.permute(0, 3, 1, 2).to(dev)).permute(0, 2, 3, 1).cpu().numpy() * 255.0
            out[i:i + batch] = np.clip(o, 0, 255)
    return out


def score_all(models, imgs, noisy, dev, batch):
    P = np.empty((len(imgs), len(models)))
    for mi, m in enumerate(models):
        den = denoise(m, noisy, dev, batch)
        P[:, mi] = [J.psnr(imgs[i], den[i]) for i in range(len(imgs))]
    return P


def score(a):
    import torch, rgbnoise
    J.log(f"torch {torch.__version__}, device {a.device}")
    dev = torch.device(a.device)
    D = L.load_discrete()
    spec_names = list(D["P"]["specialists_14"][1])
    conds = list(D["conds"])
    zoo = J._zoo()
    check = zoo[CHECK_CANDIDATE]
    imgs = {di: J.load_domain(a.imagenette, d) for di, d in enumerate(D["domains"])}

    # ---- gate 1: the cluster builds the same cells as the generating run
    worst = 0.0
    for key, s in SUITES.items():
        g = np.load(s["gen"], allow_pickle=True)
        ref = np.asarray(g["P"], float)[..., [str(x) for x in g["names"]].index(CHECK_CANDIDATE)]
        for di in imgs:
            for k, (base, p) in enumerate(s["conditions"]):
                ci = conds.index(base)
                for ii, im in enumerate(imgs[di]):
                    y = s["mod"].corrupt(im, di, ci, ii, p)
                    v = J.psnr(im, np.stack([check(y[..., c]) for c in range(3)], -1))
                    worst = max(worst, abs(v - ref[di, k, ii]))
        if worst > 1e-9:
            raise SystemExit(f"input gate failed on {key}: max |dPSNR| {worst:.3e}; this machine "
                             "does not rebuild the generated cells")
        J.log(f"input gate passed on {key}: max |dPSNR| {worst:.1e}")

    models = load_models(a.weights, dev, spec_names)

    # ---- gate 2: the networks reproduce the frozen v2 tensor
    worst = 0.0
    for di, cname in NET_GATE:
        ci = conds.index(cname)
        noisy = np.stack([rgbnoise.apply_rgb(im, cname, np.random.default_rng(J.seed_of(di, ci, ii)))
                          for ii, im in enumerate(imgs[di])])
        P = score_all(models, imgs[di], noisy, dev, a.batch)
        worst = max(worst, float(np.abs(P - D["P"]["specialists_14"][0][di, ci]).max()))
    if worst > NET_TOL:
        raise SystemExit(f"network gate failed: max |dPSNR| {worst:.4f} dB > {NET_TOL}")
    J.log(f"network gate passed on {len(NET_GATE)} frozen cells: max |dPSNR| {worst:.2e} dB")
    if a.check_only:
        return

    for key, s in SUITES.items():
        if os.path.exists(s["out"]) and not a.force:
            J.log(f"{key}: {os.path.relpath(s['out'], J.FINAL)} exists, skipping"); continue
        nc = len(s["conditions"])
        P = np.empty((len(imgs), nc, J.N_IMG, len(models)))
        for di in imgs:
            for k, (base, p) in enumerate(s["conditions"]):
                ci = conds.index(base)
                noisy = np.stack([s["mod"].corrupt(im, di, ci, ii, p) for ii, im in enumerate(imgs[di])])
                P[di, k] = score_all(models, imgs[di], noisy, dev, a.batch)
            J.log(f"{key}: domain {D['domains'][di]} done, mean {P[di].mean():.2f} dB")
        if not np.isfinite(P).all():
            raise RuntimeError(f"{key}: non-finite PSNR")
        tmp = s["out"].replace(".npz", ".tmp.npz")
        np.savez_compressed(tmp, P=P, names=np.array(spec_names), conditions=np.array(s["names"]),
                            domains=np.array(D["domains"]), torch=torch.__version__, device=a.device)
        os.replace(tmp, s["out"])
        J.log(f"wrote {os.path.relpath(s['out'], J.FINAL)}  P {P.shape}")


def analyze():
    for key, s in SUITES.items():
        J.analyze(out_npz=s["gen"], names=s["names"], conditions=s["conditions"], csv_name=s["csv"],
                  param=s["param"], pool="specialists_14", p_npz=s["out"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sc = sub.add_parser("score")
    sc.add_argument("--weights", required=True, help="folder holding M_<condition>_v2.pt")
    sc.add_argument("--imagenette", required=True, help="root holding the ten ImageNette domain folders")
    sc.add_argument("--device", default="cuda")
    sc.add_argument("--batch", type=int, default=30)
    sc.add_argument("--check-only", action="store_true")
    sc.add_argument("--force", action="store_true")
    sub.add_parser("analyze")
    a = ap.parse_args()
    if a.cmd == "score":
        score(a)
    else:
        analyze()
