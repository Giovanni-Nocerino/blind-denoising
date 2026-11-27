"""PCA figure of the new corruptions (POST-FREEZE), regenerated from notebooks/09_new_conditions_checks.ipynb.

Same basis (Figure 8: D13 of the 12,000 benchmark cells, standardised, SVD) and same layout as his figure, with two
changes so that it matches the protocol the paper and the manuscript reports:
  * JPEG is the strong-JPEG experiment with FBCNN (quality 20, 10, 5), not the first clean-JPEG run (90-10);
  * SIDD is the 1,280 validation blocks routing is evaluated on (flag 90.2%, csv/coverage_flag.csv), not the
    320 SIDD Small patches used as covering references (96%).
JPEG over noise is left out. Flag rates: the paper's s_out at the 99th percentile of the calibration cells; the new
cohorts are scored fold by fold as tools/jpeg_clean.py does; benchmark and SIDD are the published values.

    python3 tools/paper_appendices/pca_new_conditions.py      # from the bundle root
Writes tools/paper_appendices/figures/pca_new_conditions.{pdf,png}.
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
os.chdir(ROOT)
sys.path[:0] = [os.path.join(ROOT, d) for d in ("lib", "src", "tools")]
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

import loaders as L
import coverage_flag as CF
import sidd as SD
from d13_final import z13_from_z17

STRONG = os.path.join(ROOT, "experiments", "jpeg_specialist", "strong", "jc_classical.npz")
D = L.load_discrete(scale="log", specialists="v2")
Z = D["Z"]
z13 = lambda p: z13_from_z17(np.asarray(np.load(p, allow_pickle=True)["Z17"], float), D["scale"])
PG13 = z13("experiments/poisson_gaussian/pg_classical.npz")              # (10, 6, 30, 13)
JS13 = z13(STRONG)                                                         # (10, 3, 30, 13), q20/10/5
V = SD.load_validation(D, specialists="v2")                                # 1280 blocks, D13 in D's scale
Sm = SD.load_small(D, specialists="v2")

# ---------------------------------------------------------------- flag rates
seen, held = CF.scores(D)
thr = float(np.percentile(seen["s_out"], 99))


def flagged(Q13):
    nd, nc, ni = Q13.shape[:3]
    s = np.empty((nd, nc, ni))
    for td in range(nd):
        f = L.fold(D, "classical_11", td)
        Q = (Q13[td].reshape(-1, 13) - f["mu"]) / f["sd"]
        lab = np.repeat(np.arange(len(D["lib"])), (nd - 1) * ni)
        s[td] = (-CF.qda_ll(Q, CF.qda_fit(f["refs"], lab, len(D["lib"]))).max(1)).reshape(nc, ni)
    return 100 * float((s > thr).mean())


pub = pd.read_csv("csv/coverage_flag.csv").query("score == 's_out'").set_index("group").flagged
pg_pub = 100 * float(pd.read_csv("csv/poisson_gaussian_conditions.csv").query("condition == 'all 6'").flagged.iloc[0])
FL = {"Poisson-Gaussian": flagged(PG13), "JPEG (q20/10/5)": flagged(JS13),
      "benchmark withheld": 100 * float((held["s_out"] > thr).mean()),
      "SIDD (validation)": 100 * float((CF.sidd_scores(D, V, Sm)["SIDD validation"]["s_out"] > thr).mean())}
assert abs(FL["Poisson-Gaussian"] - pg_pub) < 1e-9, (FL["Poisson-Gaussian"], pg_pub)
assert abs(FL["benchmark withheld"] - 100 * pub["held-out, all 26"]) < 1e-9
assert abs(FL["SIDD (validation)"] - 100 * pub["SIDD validation blocks"]) < 1e-9
print("flag rates:", {k: round(v, 2) for k, v in FL.items()})

# ---------------------------------------------------------------- the published basis (Figure 8)
X = Z.reshape(-1, 13)
pmu, psd = X.mean(0), X.std(0)
Xs = (X - pmu) / psd
pm = Xs.mean(0)
_, sv, Vt = np.linalg.svd(Xs - pm, full_matrices=False)
Vt = Vt * np.sign(Vt[np.arange(len(Vt)), np.abs(Vt).argmax(1)])[:, None]
ev = sv ** 2 / (sv ** 2).sum()
assert np.abs(ev[:5] - pd.read_csv("csv/pca_variance.csv")["explained_variance"].values[:5]).max() < 5e-5
project = lambda A13: ((A13.reshape(-1, 13) - pmu) / psd - pm) @ Vt[:3].T
conds = [str(c) for c in D["conds"]]
sel = lambda names: project(Z[:, [conds.index(n) for n in names]])
PTS = {"Gaussian": sel(["gaussian_15", "gaussian_25", "gaussian_35", "gaussian_50"]),
       "Poisson": sel(["poisson_10", "poisson_20", "poisson_30"]),
       "Poisson-Gaussian": project(PG13),
       "JPEG (q20/10/5)": project(JS13),
       "SIDD (validation)": project(V["Z"])}
BACKDROP = project(Z)

COL = {"Gaussian": "#2f6fb3", "Poisson": "#1b7f4b", "Poisson-Gaussian": "#d1495b",
       "JPEG (q20/10/5)": "#8338b8", "SIDD (validation)": "#111111", "benchmark withheld": "#9a9a9a"}
MK = {"Gaussian": "o", "Poisson": "s", "Poisson-Gaussian": "^", "JPEG (q20/10/5)": "D", "SIDD (validation)": "*"}
SPARSE = ("JPEG (q20/10/5)", "SIDD (validation)")


def ellipse(ax, P, i, j, col, n=2.0, lw=1.7):
    xy = P[:, [i, j]]
    w, v = np.linalg.eigh(np.cov(xy.T))
    ang = np.degrees(np.arctan2(v[1, -1], v[0, -1]))
    ax.add_patch(Ellipse(xy.mean(0), *(2 * n * np.sqrt(np.maximum(w[::-1], 0))), angle=ang,
                         facecolor="none", edgecolor=col, lw=lw, ls="--", zorder=6, alpha=.95))
    return xy.mean(0)


def cloud(ax, i, j, groups=None, size=13):
    ax.scatter(BACKDROP[:, i], BACKDROP[:, j], s=2.5, c="#dcdcdc", alpha=.5, lw=0, zorder=1, rasterized=True)
    for k in (groups or PTS):
        P = PTS[k]
        ax.scatter(P[:, i], P[:, j], s=size if k != "SIDD (validation)" else 16, c=COL[k], marker=MK[k],
                   alpha=.4 if k in SPARSE else .55, lw=0, zorder=3, rasterized=True)
        c = ellipse(ax, P, i, j, COL[k])
        ax.plot(*c, marker="X", ms=11, mfc=COL[k], mec="white", mew=1.6, zorder=8, ls="")
    ax.axhline(0, lw=.5, c="#c8c8c8", zorder=0); ax.axvline(0, lw=.5, c="#c8c8c8", zorder=0)
    ax.set_xlabel(f"PC{i+1}  ({ev[i]:.1%} of variance)")
    ax.set_ylabel(f"PC{j+1}  ({ev[j]:.1%})")


fig = plt.figure(figsize=(18.8, 5.6))
# the third column is an empty spacer, so panel C's tick labels never reach into panel B
gs = fig.add_gridspec(1, 4, width_ratios=[1.18, 1.32, 0.20, 1.0], wspace=.26)

axA = fig.add_subplot(gs[0, 0])
cloud(axA, 0, 1)
axA.set_title("A.  All five groups in the benchmark basis", fontsize=11, loc="left", pad=8)

THREE = ["Gaussian", "Poisson", "Poisson-Gaussian"]
axB = fig.add_subplot(gs[0, 1])
cloud(axB, 0, 1, groups=THREE, size=10)
near = np.vstack([PTS[k] for k in THREE])[:, :2]
lo_, hi_ = np.percentile(near, [1, 99], axis=0)
pad = .30 * (hi_ - lo_)
axB.set_xlim(lo_[0] - pad[0], hi_[0] + pad[0]); axB.set_ylim(lo_[1] - pad[1], hi_[1] + pad[1])
for k, dx, dy in [("Gaussian", 62, 34), ("Poisson", -58, -30), ("Poisson-Gaussian", 66, -40)]:
    axB.annotate(k, PTS[k][:, :2].mean(0), textcoords="offset points", xytext=(dx, dy), ha="center",
                 fontsize=10.5, fontweight="bold", color=COL[k], zorder=10,
                 bbox=dict(boxstyle="round,pad=.22", fc="white", ec="none", alpha=.82),
                 arrowprops=dict(arrowstyle="-", color=COL[k], lw=1.3, shrinkA=0, shrinkB=6))
cpg = PTS["Poisson-Gaussian"][:, :3].mean(0)
d_pp = np.linalg.norm(cpg - PTS["Poisson"][:, :3].mean(0))
width = np.linalg.norm(PTS["Poisson-Gaussian"][:, :3] - cpg, axis=1).mean()
axB.set_title(f"B.  Zoom: Poisson-Gaussian sits on Poisson\n"
              f"     centroids {d_pp:.2f} apart, {d_pp / width:.2f} of its own width",
              fontsize=11, loc="left", pad=8)

axC = fig.add_subplot(gs[0, 3])
ks = sorted(FL, key=FL.get)
b = axC.barh(range(len(ks)), [FL[k] for k in ks], color=[COL[k] for k in ks], height=.62)
TICK = {"SIDD (validation)": "SIDD\n(validation)", "JPEG (q20/10/5)": "JPEG\n(q20/10/5)",
        "benchmark withheld": "benchmark\nwithheld", "Poisson-Gaussian": "Poisson-\nGaussian"}
axC.set_yticks(range(len(ks))); axC.set_yticklabels([TICK[k] for k in ks], fontsize=9.5)
axC.set_xscale("log"); axC.set_xlim(.22, 320)
axC.axvline(1, c="#444", lw=1.2, ls=":")
axC.annotate("1% = in-distribution\nrate by construction", (1, -.75), xytext=(6, 0),
             textcoords="offset points", fontsize=8.4, color="#444", va="center")
axC.set_ylim(-1.1, len(ks) - .4)
axC.bar_label(b, labels=[f" {FL[k]:.1f}%" for k in ks], fontsize=9.5, padding=2)
axC.set_xlabel("images flagged as unfamiliar (log scale)")
axC.set_title("C.  The coverage flag", fontsize=11, loc="left", pad=8)
for s in ("top", "right"):
    axC.spines[s].set_visible(False)

h = [plt.Line2D([], [], marker=MK[k], color=COL[k], ls="", ms=7.5, label=k) for k in PTS]
h += [plt.Line2D([], [], marker="o", color="#dcdcdc", ls="", ms=6.5, label="benchmark (40 conditions)"),
      plt.Line2D([], [], color="#666", ls="--", lw=1.6, label="2$\\sigma$ ellipse"),
      plt.Line2D([], [], marker="X", color="#666", ls="", ms=9, label="centroid")]
fig.legend(handles=h, loc="lower center", ncol=8, frameon=False, bbox_to_anchor=(.5, -.06), fontsize=9.2)
fig.suptitle("Poisson-Gaussian falls on the conditions it combines; JPEG drifts out; SIDD is genuinely new",
             y=1.01, fontsize=12.6)
out = os.path.join(HERE, "figures", "pca_new_conditions")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out + ".pdf", bbox_inches="tight")
fig.savefig(out + ".png", dpi=170, bbox_inches="tight")
print("wrote", out + ".pdf", "and .png;", f"PG-Poisson centroid distance {d_pp:.2f}, width {width:.2f}")
