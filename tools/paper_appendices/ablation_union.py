"""D13 ablation on the merged pool of all 36 distinct candidates (POST-FREEZE, 9 Nov 2026).

Same variants as the manuscript (five groups: correlation and radial bands merged), same folds, 1-NN,
condition -> candidate table, fixed candidate and paired bootstrap as tools/ablation_d13.py; the pool is
tools/merged_pool.build_union. The full row must reproduce the published merged-pool gain.

    python3 tools/paper_appendices/ablation_union.py      # from the bundle root
"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.chdir(ROOT); sys.path[:0] = [os.path.join(ROOT, "lib"), os.path.join(ROOT, "tools")]
import numpy as np
import loaders as L, stats as S, merged_pool as MP
from d13_final import NAMES13

GROUPS = {
    "amplitude": ["marg_var"],
    "marginal law": ["marg_skew", "marg_kurt"],
    "signal dependence": ["sig_slope"],
    "correlation + radial bands": ["spat_rlag01", "freq_band0", "freq_band1", "freq_band2", "freq_band3"],
    "spectral structure": ["peak_prom", "line_frac", "ang_conc", "anisotropy"],
}
PUBLISHED_UNION_GAIN = 1.2017359941194066
POINTWISE = GROUPS["amplitude"] + GROUPS["marginal law"] + GROUPS["signal dependence"]

idx = {n: i for i, n in enumerate(NAMES13)}
V = [("Full D13", list(range(13)))]
V += [(f"Remove {g}", [i for n, i in idx.items() if n not in names]) for g, names in GROUPS.items()]
V += [("Keep pointwise statistics only", sorted(idx[n] for n in POINTWISE)),
      ("Keep spatial statistics only", sorted(i for n, i in idx.items() if n not in POINTWISE))]

D = L.load_discrete()
Pu, un = MP.build_union(D)
D = dict(D, P={**D["P"], "union_36": (Pu, un)})
nov = [D["conds"][i] for i in D["novel"]]; fam = np.asarray(L.family_of(nov))

R = []
for lab, cols in V:
    fixed, r, oracle = L.routing_psnr(dict(D, Z=D["Z"][..., cols]), "union_36")
    R.append(r)
G = np.stack(R, -1) - fixed[..., None]
point, draws = S.boot(G)
if abs(point[0] - PUBLISHED_UNION_GAIN) > 1e-9:
    raise RuntimeError(f"full D13 gives {point[0]:.6f}, published {PUBLISHED_UNION_GAIN:.6f}")
print(f"{'variant':34s} {'vs full':>8s}  95% interval        (full gain {point[0]:+.3f} dB, oracle gap {(oracle - fixed).mean():.3f})")
for v, (lab, cols) in enumerate(V[1:], 1):
    lo, hi = S.ci(draws[:, v] - draws[:, 0]); d = point[v] - point[0]
    print(f"{lab:34s} {d:+8.2f}  [{lo:+.2f}, {hi:+.2f}]{' *' if not (lo <= 0 <= hi) else ''}")
print("\nper family, change when the group is removed (dB):")
fams = sorted(set(fam))
print(f"{'':34s}" + "".join(f"{f:>12s}" for f in fams))
for v, (lab, cols) in enumerate(V[1:6], 1):
    print(f"{lab:34s}" + "".join(f"{float((G[:, :, fam == f, v] - G[:, :, fam == f, 0]).mean()):+12.2f}" for f in fams))
