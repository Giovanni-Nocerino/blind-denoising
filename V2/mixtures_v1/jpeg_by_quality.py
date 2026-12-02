#!/usr/bin/env python3
"""JPEG q20/10/5 by quality, from TIP=1 cover_ood.py run (results/cover_ood_tip_cells.npz).

Per quality: oracle, routed gain over the fixed candidate with the 95 percent bootstrap interval
(stats.boot over domains and photographs), how often FBCNN is chosen, how often it is the per-cell
best, and the gain of always using FBCNN. -> results/jpeg_by_quality_tip.csv
CELLS=cover_ood_tip_k5_extra python jpeg_by_quality.py reads that run instead (dscon and dscon+gamma,
5-NN) -> results/jpeg_by_quality_tip_k5_extra.csv
"""
import os
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
SUB = HERE.parent.parent / "submission"
sys.path[:0] = [str(HERE), str(SUB / "lib"), str(SUB / "src"), str(SUB / "tools")]
import stats as S_

CELLS = os.environ.get("CELLS", "cover_ood_tip")
z = np.load(HERE / "results" / f"{CELLS}_cells.npz", allow_pickle=True)
DESCS = sorted({k.split("|")[0] for k in z.files if k.endswith("|g")}, key=len)
q = "JPEG q20/10/5"; names = [str(n) for n in z["names"]]; fb = names.index("FBCNN")
P = z[f"P|{q}"]; cond = z[f"cond|{q}"]; dom = z[f"dom|{q}"]; img = z[f"img|{q}"]
doms = sorted(set(dom)); di = np.array([doms.index(d) for d in dom])
rows = []
for desc in DESCS:
    for bank in ("bank", "cal seen", "cal unseen"):
        k = f"{desc}|{bank}|{q}"; g, ch, fx = z[f"{k}|g"], z[f"{k}|ch"], z[f"{k}|fixed"]
        for c in ("jpeg20", "jpeg10", "jpeg5"):
            m = cond == c; ar = np.where(m)[0]
            G = np.full((len(doms), img.max() + 1, 1, 2), np.nan)
            G[di[m], img[m], 0, 0] = g[m]; G[di[m], img[m], 0, 1] = P[ar, fb] - P[ar, fx[m]]
            pt, dr = S_.boot(G)
            rows.append(dict(descriptor=desc, bank=bank, quality=int(c[4:]), oracle=(P[ar].max(1) - P[ar, fx[m]]).mean(),
                             gain=pt[0], lo=np.percentile(dr[:, 0], 2.5), hi=np.percentile(dr[:, 0], 97.5),
                             fbcnn_chosen=(ch[m] == fb).mean(), fbcnn_best=(P[ar].argmax(1) == fb).mean(),
                             always_fbcnn=pt[1], fixed=names[int(fx[m][0])]))
df = pd.DataFrame(rows); out = "jpeg_by_quality_tip" + ("" if CELLS == "cover_ood_tip" else CELLS[len("cover_ood_tip"):])
df.to_csv(HERE / "results" / f"{out}.csv", index=False)
pd.set_option("display.width", 200)
print(df.round(2).to_string(index=False))
