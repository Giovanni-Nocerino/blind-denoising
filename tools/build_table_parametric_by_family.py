#!/usr/bin/env python3
"""Emit tables/parametric_{s2,s3}_by_family.tex from csv/parametric_per_family.csv.

Gain and oracle gap per family and pool, for each extrapolation split: S2 above the calibrated
range, S3 below it. Nothing is computed here - the csv is written by 00b and this only formats
it, so the tables cannot drift from the notebook.

`recovered` (gain / gap) is deliberately NOT printed: on the families whose gap is near zero the
ratio explodes (-59.9 for correlated under S3, general-purpose) and says nothing that the two dB
columns do not already say.
"""
import os
import pandas as pd

FINAL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POOLS = ["Operators", "Pretrained", "Hybrid"]
SPLITS = {"S2": "above the calibrated range", "S3": "below the calibrated range"}

src = pd.read_csv(os.path.join(FINAL, "csv", "parametric_per_family.csv"))
src = src[src.protocol == "unified"]

for split, serves in SPLITS.items():
    d = src[src.split == split]
    fams = list(dict.fromkeys(d.family))              # csv order is G.FAMILY_ORDER
    wide = {p: d[d.toolbox == p].set_index("family") for p in POOLS}
    rows = []
    for f in fams:
        cells = []
        for p in POOLS:
            r = wide[p].loc[f]
            cells += [f"{r.gain:.2f}", f"{r.headroom:.2f}"]
        rows.append(f"{f} & " + " & ".join(cells) + r" \\")
    mean = []
    for p in POOLS:
        mean += [f"{wide[p].gain.mean():.2f}", f"{wide[p].headroom.mean():.2f}"]

    out = "\n".join([
        f"% {split}: severities {serves}. gain = routing gain, gap = oracle gap, dB.",
        r"\begin{tabular}{l rr rr rr}",
        r"\toprule",
        r"& \multicolumn{2}{c}{Classical} & \multicolumn{2}{c}{General-purpose}"
        r" & \multicolumn{2}{c}{Hybrid} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r"Family & gain & gap & gain & gap & gain & gap \\",
        r"\midrule", *rows, r"\midrule",
        r"All ten & " + " & ".join(mean) + r" \\",
        r"\bottomrule", r"\end{tabular}", ""])
    p = os.path.join(FINAL, "tables", f"parametric_{split.lower()}_by_family.tex")
    open(p, "w").write(out)
    print(f"wrote {p}")

    print(f"\n{split} ({serves})")
    print(f"{'family':12s}  {'Classical':>16s}  {'General-purpose':>16s}  {'Hybrid':>16s}")
    print(f"{'':12s}  {'gain':>7s}{'gap':>9s}  {'gain':>7s}{'gap':>9s}  {'gain':>7s}{'gap':>9s}")
    for f in fams:
        cells = "".join(f"  {wide[p].loc[f].gain:7.2f}{wide[p].loc[f].headroom:9.2f}"
                        for p in POOLS)
        print(f"{f:12s}{cells}")
    print(f"{'All ten':12s}" + "".join(f"  {wide[p].gain.mean():7.2f}{wide[p].headroom.mean():9.2f}"
                                       for p in POOLS))
    print()
