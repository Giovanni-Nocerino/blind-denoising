#!/usr/bin/env python3
"""Emit tables/parametric_s3_by_family.tex from csv/parametric_per_family.csv.

Answers the question "which families account for the S3 shortfall": gain and oracle gap per
family and pool at severities below the calibrated range. Nothing is computed here - the csv is
written by 00b and this only formats it, so the table cannot drift from the notebook.
"""
import os
import pandas as pd

FINAL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POOLS = ["Operators", "Pretrained", "Hybrid"]
LABEL = {"Operators": "Classical", "Pretrained": "General-purpose", "Hybrid": "Hybrid"}

d = pd.read_csv(os.path.join(FINAL, "csv", "parametric_per_family.csv"))
d = d[(d.protocol == "unified") & (d.split == "S3")]
fams = list(dict.fromkeys(d.family))           # csv order is G.FAMILY_ORDER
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
    r"\begin{tabular}{l rr rr rr}",
    r"\toprule",
    r"& \multicolumn{2}{c}{Classical} & \multicolumn{2}{c}{General-purpose}"
    r" & \multicolumn{2}{c}{Hybrid} \\",
    r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
    r"Family & gain & gap & gain & gap & gain & gap \\",
    r"\midrule", *rows, r"\midrule",
    r"All ten & " + " & ".join(mean) + r" \\",
    r"\bottomrule", r"\end{tabular}", ""])
p = os.path.join(FINAL, "tables", "parametric_s3_by_family.tex")
open(p, "w").write(out)
print(f"wrote {p}\n"); print(out)
