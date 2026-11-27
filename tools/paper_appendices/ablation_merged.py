"""Ablation row "remove correlation + radial bands" for manuscript tables (POST-FREEZE, 9 Nov 2026).

The six groups of tools/ablation_d13.py were fixed before its first run. This merged group (spat_rlag01 and
freq_band0-3 removed together) was added afterwards, once the six-group table had been seen. Same folds,
1-NN, table, fixed candidate and paired bootstrap as tools/ablation_d13.py.

    python3 tools/paper_appendices/ablation_merged.py      # from the bundle root
"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.chdir(ROOT); sys.path[:0] = [os.path.join(ROOT, "lib"), os.path.join(ROOT, "tools")]
import numpy as np
import loaders as L, stats as S
from d13_final import NAMES13

DROP = ["spat_rlag01", "freq_band0", "freq_band1", "freq_band2", "freq_band3"]
POOLS = ("classical_11", "specialists_14", "sota_8", "mixed_best_18")
PUBLISHED_GAIN = {"classical_11": 1.3634517756881428, "specialists_14": 1.5772829581195444,
                  "sota_8": 0.14239858933676872, "mixed_best_18": 0.9857558722818381}
SHOW_FAMILIES = ("correlated", "banding", "annular")


def num(x, star=False):
    s = f"{x:+.2f}".replace("-", "$-$")
    return s + ("$^{*}$" if star else "")


def ci(lo, hi):
    return "{\\scriptsize[" + f"{lo:.2f}, {hi:.2f}".replace("-", "$-$") + "]}"


D = L.load_discrete()
keep = [i for i, n in enumerate(NAMES13) if n not in DROP]
nov = [D["conds"][i] for i in D["novel"]]; fam = np.asarray(L.family_of(nov))
row, frows = [], {f: [] for f in SHOW_FAMILIES}
for tb in POOLS:
    fixed, full, _ = L.routing_psnr(D, tb)
    _, merged, _ = L.routing_psnr(dict(D, Z=D["Z"][..., keep]), tb)
    G = np.stack([full - fixed, merged - fixed], -1)
    point, draws = S.boot(G)
    if abs(point[0] - PUBLISHED_GAIN[tb]) > 1e-9:
        raise RuntimeError(f"{tb}: full D13 does not reproduce the published gain")
    d = point[1] - point[0]; lo, hi = S.ci(draws[:, 1] - draws[:, 0])
    row.append(f"{num(d, not (lo <= 0 <= hi))} {ci(lo, hi)}")
    for f in SHOW_FAMILIES:
        m = fam == f
        frows[f].append(num(float((G[:, :, m, 1] - G[:, :, m, 0]).mean())))
print("Remove correlation + radial bands & " + " & ".join(row) + r" \\")
for f in SHOW_FAMILIES:
    print(f"correlation + radial bands & {f} & " + " & ".join(frows[f]) + r" \\")
