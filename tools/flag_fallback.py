"""Route only when the descriptor says the image is covered; otherwise run the fixed choice.

    python tools/flag_fallback.py          # from the bundle root or from tools/

POST-FREEZE ANALYSIS, declared as such. Written on 6 November 2026 after the ICLR 2027 reviews
(reviewer q5fo, question 3: in practice the noise is unknown and no clean reference exists; reviewer
eBVG, weakness 2: noise outside the designed space). The paper's Limitations name a fallback to the
best overall denoiser as a natural extension; this script measures it. It is a safeguard, not
evidence that routing works on real noise, and must not be written as such: on SIDD the gated rule
IS the fixed choice on most blocks, so not losing to the fixed choice there holds largely by
construction.

THE RULE, fixed before the first run, with nothing tuned:

    flag(x)  = score(x) > the 99th percentile of the scores of the calibration images
               (exactly the flag of Section 4.5 / Appendix K, from tools/coverage_flag.py)
    gated(x) = calibration-fixed candidate   if flag(x)
               1-NN routed candidate         otherwise

    score    s_out (primary: the paper's flag) and d1, the distance to the nearest reference
             (secondary: routing already computes it, and it flags less)

EVALUATION, unchanged from the paper:

    synthetic   the 26 held-out conditions, leave-one-domain-out (scores, threshold, references,
                table and fixed candidate all from the nine training domains), cell mean and the
                paired bootstrap of stats.boot (5000 replicates, seed 20260915)
    SIDD        the 1280 sRGB validation blocks routed against the synthetic library alone (all
                ten domains), the synthetic calibration-fixed candidate as the fallback, and the
                cluster bootstrap over SIDD images of lib/sidd.py (5000 replicates, seed 20260917)

Checks: the synthetic routed gain reproduces the published value per pool, the SIDD routed gain
reproduces csv/sidd_cost.csv, and the shares flagged reproduce csv/coverage_flag.csv.

Writes csv/flag_fallback.csv (with the matching tables/flag_fallback.tex).
"""
from __future__ import annotations

import os, sys
import numpy as np
import pandas as pd

FINAL = os.path.abspath("..") if os.path.isdir(os.path.join("..", "lib")) else os.getcwd()
os.chdir(FINAL); sys.path.insert(0, os.path.join(FINAL, "lib")); sys.path.insert(0, os.path.join(FINAL, "tools"))

import loaders as L
import stats as S
import sidd as SD
import coverage_flag as CF

POOLS = ("classical_11", "specialists_14", "sota_8", "mixed_best_18")
PUBLISHED_GAIN = {"classical_11": 1.3634517756881428, "specialists_14": 1.5772829581195444,
                  "sota_8": 0.14239858933676872, "mixed_best_18": 0.9857558722818381}
SCORES = ("s_out", "d1")


def sidd_routing(D, V, tb):
    """(routed, fixed, oracle, hindsight) PSNR per SIDD block; the Z13 arm of sidd.cost()."""
    R, lab = SD._syn(D, SD._cols("Z13"))
    mu, sd = R.mean(0), np.where(R.std(0) < 1e-12, 1.0, R.std(0))
    _, j = SD._nn((V["Z"] - mu) / sd, (R - mu) / sd)
    Psyn = D["P"][tb][0][:, D["lib"]]
    perf = Psyn.mean(axis=(0, 2)); fx = int(Psyn.mean(axis=(0, 1, 2)).argmax())
    Pv = V["P"][tb]
    routed = Pv[np.arange(len(Pv)), perf.argmax(1)[lab[j]]]
    hind = int(Pv.mean(0).argmax())
    return routed, Pv[:, fx], Pv.max(1), Pv[:, hind]


def main():
    D = L.load_discrete(scale="log", specialists="v2")
    V = SD.load_validation(D, specialists="v2")
    Sm = SD.load_small(D, specialists="v2")
    seen, held = CF.scores(D)
    sid = CF.sidd_scores(D, V, Sm)["SIDD validation"]
    pub_cov = pd.read_csv(os.path.join(FINAL, "csv", "coverage_flag.csv"))
    pub_sidd = pd.read_csv(os.path.join(FINAL, "csv", "sidd_cost.csv"))

    rows = []
    for s in SCORES:
        thr = float(np.percentile(seen[s], 99))
        fl = (held[s] > thr).transpose(0, 2, 1)                       # (dom, img, cond)
        fs = sid[s] > thr
        for grp, share in (("held-out, all 26", fl.mean()), ("SIDD validation blocks", fs.mean())):
            ref = pub_cov[(pub_cov.score == s) & (pub_cov.group == grp)].flagged
            if len(ref) != 1 or abs(float(ref.iloc[0]) - share) > 1e-12:
                raise RuntimeError(f"{s} {grp}: flagged {share:.6f}, coverage_flag.csv {ref.values}")

        for tb in POOLS:
            # ---- synthetic, held-out conditions
            fixed, routed, oracle = L.routing_psnr(D, tb)
            gated = np.where(fl, fixed, routed)
            A = np.stack([routed - fixed, gated - fixed, oracle - fixed], -1)
            pt, dr = S.boot(A)
            if abs(pt[0] - PUBLISHED_GAIN[tb]) > 1e-9:
                raise RuntimeError(f"{tb}: routed gain {pt[0]:.6f}, published {PUBLISHED_GAIN[tb]:.6f}")
            g_lo, g_hi = S.ci(dr[:, 1]); d_lo, d_hi = S.ci(dr[:, 1] - dr[:, 0])

            # ---- SIDD validation, synthetic references only
            r, f, o, h = sidd_routing(D, V, tb)
            gs = np.where(fs, f, r)
            M = np.stack([r - f, gs - f, gs - r, o - f, h - f], 1)
            spt, sdr = SD.cluster_boot(M, V["images"])
            slo, shi = SD.ci(sdr)
            ref = pub_sidd[(pub_sidd.arm == "Z13") & (pub_sidd.pool == tb)
                           & (pub_sidd.metric == "gain vs synthetic fixed")].value
            if len(ref) != 1 or abs(float(ref.iloc[0]) - spt[0]) > 1e-9:
                raise RuntimeError(f"{tb}: SIDD routed gain {spt[0]:.6f}, sidd_cost.csv {ref.values}")

            rows.append(dict(
                score=s, threshold=thr, pool=tb, pool_label=L.POOL_LABEL[tb],
                syn_flagged=float(fl.mean()),
                syn_routed_gain=float(pt[0]), syn_gated_gain=float(pt[1]),
                syn_gated_lo=g_lo, syn_gated_hi=g_hi,
                syn_gated_vs_routed=float(pt[1] - pt[0]), syn_gated_vs_routed_lo=d_lo,
                syn_gated_vs_routed_hi=d_hi, syn_gated_vs_routed_sig=not (d_lo <= 0 <= d_hi),
                syn_oracle_gap=float(pt[2]), syn_gated_recovered=float(pt[1] / pt[2]),
                sidd_flagged=float(fs.mean()),
                sidd_routed_gain=float(spt[0]), sidd_routed_lo=float(slo[0]), sidd_routed_hi=float(shi[0]),
                sidd_gated_gain=float(spt[1]), sidd_gated_lo=float(slo[1]), sidd_gated_hi=float(shi[1]),
                sidd_gated_vs_routed=float(spt[2]), sidd_gated_vs_routed_lo=float(slo[2]),
                sidd_gated_vs_routed_hi=float(shi[2]),
                sidd_oracle_gap=float(spt[3]), sidd_hindsight_fixed_gain=float(spt[4]),
                bootstrap=f"synthetic: stats.boot, {S.N_BOOT} replicates, seed {S.SEED}; "
                          f"SIDD: cluster over images, {SD.N_BOOT} replicates, seed {SD.SEED}"))
            print(f"{s:5s} {L.POOL_LABEL[tb]:16s} synthetic: routed {pt[0]:+.3f} gated {pt[1]:+.3f} "
                  f"(diff {pt[1] - pt[0]:+.3f} [{d_lo:+.3f}, {d_hi:+.3f}])   SIDD: routed {spt[0]:+.3f} "
                  f"gated {spt[1]:+.3f} [{slo[1]:+.3f}, {shi[1]:+.3f}]  flagged {fs.mean():.3f}",
                  flush=True)

    S.write(pd.DataFrame(rows), "flag_fallback")
    print("wrote csv/flag_fallback.csv")


if __name__ == "__main__":
    main()
