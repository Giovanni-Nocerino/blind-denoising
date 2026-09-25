"""Can the descriptor alone say whether a query is covered by the references?

Two scores, both computed from the Z13 descriptor and nothing else - no denoiser is run.

    d1      Euclidean distance, in the library-standardised space, to the nearest reference.
            The same quantity the 1-NN router already computes on its way to a decision.
    s_out   negative log-likelihood of the query under the best-fitting calibration condition:
            one Gaussian per calibration condition, mean and Ledoit-Wolf shrunk covariance
            estimated from that condition's references, and s_out = -max_c log N(z; mu_c, S_c).
            Large means no calibration condition explains the query.

Both are computed leave-one-domain-out on the synthetic suite: the fold's nine training domains
fit the standardisation and the Gaussians, and the held-out domain contributes only queries. The
threshold is the 99th percentile of the scores of the CALIBRATION images, so it flags 1 percent
of them by construction. SIDD blocks are scored against the same Gaussians fitted on all ten
domains, since no SIDD image is ever in the library.

Reports, per score: the share flagged in each group, and the routing gain over calibration-fixed
on the unflagged versus the flagged synthetic held-out images.
"""
from __future__ import annotations

import os, sys
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

FINAL = os.path.abspath("..") if os.path.isdir(os.path.join("..", "lib")) else os.getcwd()
os.chdir(FINAL); sys.path.insert(0, os.path.join(FINAL, "lib"))

import loaders as L
import stats as S
import sidd as SD

POOLS = ("classical_11", "specialists_14", "sota_8", "mixed_best_18")


def qda_fit(R, lab, k):
    return [(R[lab == l].mean(0), LedoitWolf().fit(R[lab == l]).covariance_) for l in range(k)]


def qda_ll(Q, fits):
    out = np.empty((len(Q), len(fits)))
    for j, (m, C) in enumerate(fits):
        Lc = np.linalg.cholesky(C)
        z = np.linalg.solve(Lc, (Q - m).T)
        out[:, j] = -0.5 * (z ** 2).sum(0) - np.log(np.diag(Lc)).sum()
    return out


def scores(D):
    """Leave-one-domain-out d1 and s_out for the calibration and the held-out images,
    plus the same for the SIDD blocks against the all-domain fit."""
    Z = D["Z"]; nd, nc, ni, nf = Z.shape
    lib, novel = np.asarray(D["lib"]), np.asarray(D["novel"])
    seen = {"d1": [], "s_out": []}
    held = {"d1": np.empty((nd, len(novel), ni)), "s_out": np.empty((nd, len(novel), ni))}
    for td in range(nd):
        tr = np.array([d for d in range(nd) if d != td])
        A = Z[tr][:, lib]; R = A.transpose(1, 0, 2, 3).reshape(-1, nf)
        lab = np.repeat(np.arange(len(lib)), len(tr) * ni)
        mu, sd = R.mean(0), np.where(R.std(0) < 1e-12, 1.0, R.std(0))
        Rs = (R - mu) / sd
        fits = qda_fit(Rs, lab, len(lib))
        for tag, cs in (("seen", lib), ("held", novel)):
            Q = (Z[td, cs].reshape(-1, nf) - mu) / sd
            d1, _ = SD._nn(Q, Rs)
            so = -qda_ll(Q, fits).max(1)
            if tag == "seen":
                seen["d1"].append(d1); seen["s_out"].append(so)
            else:
                held["d1"][td] = d1.reshape(len(novel), ni)
                held["s_out"][td] = so.reshape(len(novel), ni)
    seen = {k: np.concatenate(v) for k, v in seen.items()}
    return seen, held


def sidd_scores(D, V, Sm):
    Z = D["Z"]; nf = Z.shape[-1]
    lib = np.asarray(D["lib"])
    A = Z[:, lib]; R = A.transpose(1, 0, 2, 3).reshape(-1, nf)
    lab = np.repeat(np.arange(len(lib)), Z.shape[0] * Z.shape[2])
    mu, sd = R.mean(0), np.where(R.std(0) < 1e-12, 1.0, R.std(0))
    Rs = (R - mu) / sd
    fits = qda_fit(Rs, lab, len(lib))
    out = {}
    for name, Zq in (("SIDD validation", V["Z"]), ("SIDD Small", Sm["Z"])):
        Q = (Zq - mu) / sd
        d1, _ = SD._nn(Q, Rs)
        out[name] = dict(d1=d1, s_out=-qda_ll(Q, fits).max(1))
    return out


def boot_groups(num, den, mask, n_boot=None, seed=None):
    """Flagged / unflagged means and recovered fractions under the DISCRETE bootstrap: content
    domains and photograph identities resampled jointly, conditions never resampled, same
    replicate count and seed as stats.boot, and the same RNG draw order. Ratio of sums, because
    the split is inside the cell and a cell mean is not available."""
    n_boot = n_boot or S.N_BOOT; seed = S.SEED if seed is None else seed
    nd, ni, _ = num.shape
    rng = np.random.default_rng(seed)
    di = rng.integers(0, nd, size=(n_boot, nd)); ii = rng.integers(0, ni, size=(n_boot, ni))
    idx = (di[:, :, None], ii[:, None, :])
    out = []
    for m in (mask, ~mask):
        G = (num * m).sum(2); H = (den * m).sum(2); C = m.sum(2).astype(float)
        g = G[idx].sum((1, 2)); h = H[idx].sum((1, 2)); c = np.maximum(C[idx].sum((1, 2)), 1)
        out.append((g / c, h / c))
    (gf, hf), (gu, hu) = out
    return dict(rec_flagged=gf / hf, rec_unflagged=gu / hu)


def report(D, V, Sm):
    seen, held = scores(D)
    sid = sidd_scores(D, V, Sm)
    novel = np.asarray(D["novel"]); conds = np.array(D["conds"])
    fam = L.family_of(conds)
    is_mix = np.array([fam[c] == "mixture" for c in novel])
    rows, gains = [], []
    for s in ("s_out", "d1"):
        thr = float(np.percentile(seen[s], 99))
        H = held[s]                                        # (dom, cond, img)
        flag = H > thr
        groups = [("calibration conditions", seen[s] > thr, len(seen[s])),
                  ("held-out, all 26", flag.ravel(), flag.size),
                  ("held-out primitives (12)", flag[:, ~is_mix].ravel(), flag[:, ~is_mix].size),
                  ("held-out mixtures (14)", flag[:, is_mix].ravel(), flag[:, is_mix].size),
                  ("SIDD validation blocks", sid["SIDD validation"][s] > thr, len(V["Z"])),
                  ("SIDD Small patches", sid["SIDD Small"][s] > thr, len(Sm["Z"]))]
        for g, f, n in groups:
            rows.append(dict(score=s, threshold=thr, group=g, n=n, flagged=float(np.mean(f))))
        fl = flag.transpose(0, 2, 1)                       # (dom, img, cond), as routing_psnr
        for tb in POOLS:
            if tb not in D["P"]:
                continue
            fixed, routed, oracle = L.routing_psnr(D, tb)
            g = routed - fixed; h = oracle - fixed
            b = boot_groups(g, h, fl)
            d = b["rec_unflagged"] - b["rec_flagged"]
            lo, hi = S.ci(d)
            gains.append(dict(score=s, pool=L.POOL_LABEL[tb], threshold=thr,
                              n_flagged=int(fl.sum()), n_unflagged=int((~fl).sum()),
                              gain_flagged=float(g[fl].mean()), gain_unflagged=float(g[~fl].mean()),
                              headroom_flagged=float(h[fl].mean()),
                              headroom_unflagged=float(h[~fl].mean()),
                              rec_flagged=float(g[fl].mean() / h[fl].mean()),
                              rec_unflagged=float(g[~fl].mean() / h[~fl].mean()),
                              delta_recovered=float(g[~fl].mean() / h[~fl].mean()
                                                    - g[fl].mean() / h[fl].mean()),
                              delta_lo=lo, delta_hi=hi, significant=not (lo <= 0 <= hi),
                              bootstrap="discrete: domains and photographs jointly, "
                                        f"{S.N_BOOT} replicates, seed {S.SEED}"))
    return pd.DataFrame(rows), pd.DataFrame(gains)


if __name__ == "__main__":
    pd.set_option("display.width", 200, "display.max_columns", 30)
    D = L.load_discrete(scale="log", specialists="v2")
    V = SD.load_validation(D, specialists="v2")
    Sm = SD.load_small(D, specialists="v2")
    cov, gn = report(D, V, Sm)
    print("\n=== share flagged at the 99th percentile of the calibration images ===\n")
    print(cov.to_string(index=False, float_format=lambda x: f"{x:9.4f}"))
    print("\n=== routing gain over calibration-fixed, unflagged vs flagged, "
          "synthetic held-out images ===\n")
    print(gn.to_string(index=False, float_format=lambda x: f"{x:9.3f}"))
    out = os.path.join(FINAL, "csv")
    cov.to_csv(os.path.join(out, "coverage_flag.csv"), index=False)
    gn.to_csv(os.path.join(out, "coverage_flag_gain.csv"), index=False)
    print(f"\nwritten to {out}")
