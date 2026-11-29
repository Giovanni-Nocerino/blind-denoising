#!/usr/bin/env python3
"""Strong clean JPEG: qualities 20, 10 and 5, in place of 90 / 70 / 50 / 30 / 10.

    python strong_jpeg.py generate [--workers N]       # cells, D13, input PSNR, classical pool (CPU)
    python strong_jpeg.py score --device cuda          # gates, specialists + 12 networks + FBCNN (GPU)
    python strong_jpeg.py analyze                      # routing, as score_route.py analyze

POST-FREEZE, declared as such (9 November 2026). Decided AFTER the five-quality clean-JPEG results
(tools/jpeg_clean.py, 8 November) and the FBCNN routing (score_route.py) had been seen. The reason
given: at quality 90 no candidate of any pool beats the undenoised image on average (oracle over the
37 candidates of the merged pool + FBCNN 40.97 dB against 40.98 dB input), and at 70 the best mean
candidate equals the input, so those levels test nothing about denoising. The five-quality results
are kept as they are; this is a second, separate set of cells.

Everything is jpeg_clean.py's own code (imported, not copied): the same photographs, the same
corruption (jpeg_conditions.jpeg: PIL, 4:2:0, optimize=False), the same descriptor, the same gates;
only QUALITIES and the output folder change. Quality 10 is in both sets, and `generate` checks that
its cells reproduce the five-quality tensor exactly.

FBCNN (score_route.load_fbcnn, sha256-checked) is scored on the new cells in the same GPU job; its
PSNR on the 40 frozen conditions is taken from results/m_jpeg_fbcnn_scores.npz.
"""
from __future__ import annotations
import argparse, os, sys, time
from pathlib import Path
import numpy as np

os.environ.setdefault("JPEG_VARIANT", "fbcnn")
HERE = Path(__file__).resolve().parent
import score_route as SR                          # noqa: E402  (imports jpeg_clean with five qualities)

JCL, J, L = SR.JCL, SR.J, SR.L
OLD_OUT = JCL.OUT                                  # the five-quality classical tensor, for the q10 check
QUALITIES = (20, 10, 5)
STRONG = HERE / "strong"


def _patch():
    """Point jpeg_clean (and score_route) at the strong-JPEG cells."""
    JCL.QUALITIES = QUALITIES
    JCL.NAMES = [f"jpeg{q}" for q in QUALITIES]
    JCL.NC = len(QUALITIES)
    JCL.DIR = str(STRONG)
    JCL.OUT = str(STRONG / "jc_classical.npz")
    JCL.SPEC_OUT = str(STRONG / "jc_specialists_v2.npz")
    JCL.GPU_OUT = str(STRONG / "jc_general_gpu.npz")
    JCL.CACHE = str(STRONG / "cache")
    SR.NC, SR.Q = JCL.NC, JCL.QUALITIES
    SR.LOW = [QUALITIES.index(10), QUALITIES.index(5)]      # the "q30+q10" protocol becomes q10+q5
    SR.SCORES = STRONG / "fbcnn_scores.npz"
    SR.SUFFIX = "_strong"
    STRONG.mkdir(exist_ok=True)


def generate(a):
    import multiprocessing as mp
    _patch()
    mp.set_start_method("fork", force=True)       # workers must inherit the patched jpeg_clean module
    JCL.generate(str(SR.IMAGENETTE), a.workers)
    new, old = np.load(JCL.OUT, allow_pickle=True), np.load(OLD_OUT, allow_pickle=True)
    kn, ko = QUALITIES.index(10), [str(x) for x in old["conditions"]].index("jpeg10")
    if [str(x) for x in new["names"]] != [str(x) for x in old["names"]]:
        raise SystemExit("classical candidate order differs from the five-quality tensor")
    for key in ("P", "Z17", "input_psnr"):
        d = np.abs(np.asarray(new[key], float)[:, kn] - np.asarray(old[key], float)[:, ko]).max()
        if d > 1e-9:
            raise SystemExit(f"q10 {key} does not reproduce the five-quality tensor: max |diff| {d:.3e}")
    J.log("q10 cells reproduce the five-quality tensor exactly (P, Z17, input PSNR)")


def score(a):
    import torch
    _patch()
    JCL.score(argparse.Namespace(imagenette=str(SR.IMAGENETTE), specialists=str(SR.SPEC_WEIGHTS),
                                 device=a.device, batch=a.batch, check_only=False))
    dev = torch.device(a.device)
    m = SR.load_fbcnn(dev); J.log("FBCNN loaded (sha256 checked)")
    D = L.load_discrete()
    Pj = np.empty((len(D["domains"]), JCL.NC, J.N_IMG))
    for di, d in enumerate(D["domains"]):
        imgs = J.load_domain(str(SR.IMAGENETTE), d)
        for k, q in enumerate(QUALITIES):
            y = np.stack([JCL.corrupt(im, q) for im in imgs])
            Pj[di, k] = SR.SN.score_all([m], imgs, y, dev, a.batch)[:, 0]
    old = np.load(SR.RES / "m_jpeg_fbcnn_scores.npz", allow_pickle=True)
    d10 = np.abs(Pj[:, QUALITIES.index(10)] - np.asarray(old["P_jpeg"], float)[:, 4]).max()
    J.log(f"FBCNN q10 against the five-quality run: max |dPSNR| {d10:.2e} dB")
    np.savez_compressed(SR.SCORES, P_frozen=old["P_frozen"], P_jpeg=Pj, conditions=old["conditions"],
                        jpeg_conditions=np.array(JCL.NAMES), domains=np.array(D["domains"]),
                        device=str(dev), torch=torch.__version__)
    J.log(f"wrote {SR.SCORES}")


def analyze(a):
    _patch()
    SR.analyze()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate"); g.add_argument("--workers", type=int, default=8)
    s = sub.add_parser("score"); s.add_argument("--device", default="cuda"); s.add_argument("--batch", type=int, default=30)
    sub.add_parser("analyze")
    a = ap.parse_args()
    {"generate": generate, "score": score, "analyze": analyze}[a.cmd](a)
