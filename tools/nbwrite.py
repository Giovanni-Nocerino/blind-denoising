"""Shared helper: turn a list of (kind, source) into a notebook file."""
import json, os

def write(cells, name):
    out = []
    for i, (kind, src) in enumerate(cells):
        c = {"cell_type": kind, "metadata": {}, "id": f"{kind[0]}{i}",
             "source": src.strip("\n").splitlines(True)}
        if kind == "code":
            c["execution_count"] = None; c["outputs"] = []
        out.append(c)
    nb = {"cells": out, "metadata": {"kernelspec": {"display_name": "Python 3",
          "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "notebooks", name)
    json.dump(nb, open(p, "w"), indent=1)
    print(f"{len(cells)} cells -> {p}")

HEAD = '''
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

FINAL = os.path.abspath("..") if os.path.isdir(os.path.join("..", "lib")) else os.getcwd()
os.chdir(FINAL); sys.path.insert(0, os.path.join(FINAL, "lib"))
import style
style.apply()

POOLS = ["classical_11", "specialists_14", "sota_8", "mixed_best_18"]
LABEL = {"classical_11": "Classical", "specialists_14": "Specialists",
         "sota_8": "General-purpose", "mixed_best_18": "Hybrid"}
csv = lambda n: pd.read_csv(os.path.join("csv", n + ".csv"))
def mpl_blend(hex_color, weight, bg="#ffffff"):
    """A lighter step of the same hue: weight 1 is the colour, 0 is the page."""
    import matplotlib.colors as mc
    c = np.array(mc.to_rgb(hex_color)); b = np.array(mc.to_rgb(bg))
    return tuple(weight * c + (1 - weight) * b)

print("figures read csv/ only; nothing here recomputes a number")
'''
