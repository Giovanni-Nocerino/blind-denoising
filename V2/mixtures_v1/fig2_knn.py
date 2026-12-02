#!/usr/bin/env python3
"""Fig. 2(a) with the 5-NN router instead of the single nearest neighbour. Post-freeze (2 Dec 2026).

    TIP=1 python fig2_knn.py        # -> results/fig2_tip_agreement_knn.csv

Same setting as fig_tip.fig2: 105 conditions (60 single-noise, 45 mixtures), references from the
other nine domains, dscon + gamma standardised on the references, pool of 36. For k in (1, 5):
  same condition       the plurality condition of the k neighbours is the query's (k = 1: the
                       nearest one)
  same best candidate  the router's choice (mean of the neighbours' condition PSNR vectors, argmax)
                       is the best candidate of the query's condition
  permuted baseline    the same, with the condition -> PSNR-vector assignment permuted at random
                       among the conditions (each vector keeps its argmax, so the number of
                       conditions each candidate wins is unchanged); mean over 200 permutations.
For k = 1 the permuted baseline equals the closed form of lib/decision.py in expectation.
The computation is fig_tip.agreement(); fig_tip.py plots k = 5.
"""
from __future__ import annotations
import os, sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
os.environ.setdefault("TIP", "1")
sys.path.insert(0, str(HERE))
import fig_tip as FT                                                 # noqa: E402

KS = (1, 5)


def main():
    T = FT.agreement(FT.load(), ks=KS)
    T.to_csv(FT.R / "fig2_tip_agreement_knn.csv", index=False)
    T["txt"] = [f"{100 * v:.1f} [{100 * a:.1f}, {100 * b:.1f}]" for v, a, b in zip(T.value, T.lo, T.hi)]
    pd.set_option("display.width", 200)
    print(T.pivot_table(index=["queries", "k"], columns="arm", values="txt", aggfunc="first").to_string())


if __name__ == "__main__":
    main()
