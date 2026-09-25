#!/usr/bin/env python3
"""Why extrapolating downward costs more than extrapolating upward.

    python tools/parametric_direction_asymmetry.py

Two facts, both read off the frozen parametric cells, no model fitted here.

1. The best candidate per severity level. Upward the argmax SATURATES: one candidate wins
   levels 4, 5 and 6 in almost every family and pool. Downward it does not - the winner at the
   mildest levels is a different object, not a milder setting of the same one.
2. The boundary-substitution cost: what it costs to serve a test level with the best candidate
   of the nearest CALIBRATED level (level 3 for S2, level 4 for S3). This is the ceiling the
   router works under, before any retrieval error: if the argmax does not move, a severity error
   is free; if it moves, the gap is lost however good the retrieval is.

The asymmetry in (2) is the answer to "why is downward the hard direction". Note that a candidate
best only at low severities is never the best of any S3 calibration condition, so it is absent
from the condition -> candidate table and the router cannot emit it at all.
"""
import glob
import os
import pickle
import sys

import numpy as np

FINAL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(FINAL, "lib"))
import loaders as L                                                            # noqa: E402

P_ = L.load_parametric()
CELLS, POOLS = P_["cells_dir"], P_["protocol"]["toolboxes"]
files = sorted(glob.glob(os.path.join(CELLS, "*.pkl")))
cand = pickle.load(open(files[0], "rb"))["candidate_ids"]
idx = {tb: [cand.index(c) for c in POOLS[tb]["members"]
             if c not in L.EXCLUDED_CANDIDATES] for tb in POOLS}

acc = {}
for f in files:
    d = pickle.load(open(f, "rb"))
    acc.setdefault((d["family"], d["level"]), []).append(d["psnr"])
fams = sorted({k[0] for k in acc})
P = np.array([[np.concatenate(acc[(f, l)], 0).mean(0) for l in range(1, 7)] for f in fams])

print("1. Best candidate per level (1 = mildest)\n")
for tb in ("Operators", "Pretrained", "Hybrid"):
    j = idx[tb]
    print(f"  --- {tb}")
    for fi, f in enumerate(fams):
        b = [cand[j[int(np.argmax(P[fi, l, j]))]] for l in range(6)]
        print(f"     {f:12s} {' | '.join(x[:13] for x in b)}")
    print()

print("2. Boundary-substitution cost, dB below that level's own oracle\n")
print(f"  {'pool':12s} {'family':12s} {'S2 up':>8s} {'S3 down':>8s}")
for tb in ("Operators", "Pretrained", "Hybrid"):
    j = idx[tb]
    rows = []
    for fi, f in enumerate(fams):
        best = lambda l, fi=fi: j[int(np.argmax(P[fi, l, j]))]
        rows.append((f,
                     np.mean([P[fi, l, j].max() - P[fi, l, best(2)] for l in (3, 4, 5)]),
                     np.mean([P[fi, l, j].max() - P[fi, l, best(3)] for l in (0, 1, 2)])))
    for f, u, d in sorted(rows, key=lambda r: -r[2]):
        print(f"  {tb:12s} {f:12s} {u:8.3f} {d:8.3f}")
    print(f"  {tb:12s} {'MEAN':12s} {np.mean([r[1] for r in rows]):8.3f} "
          f"{np.mean([r[2] for r in rows]):8.3f}\n")
