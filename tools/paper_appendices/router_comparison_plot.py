"""Bar plot: D13 1-NN (the paper's router) against the strongest learned router on D13 and the strongest
readout of the CNN (Liu's network retrained on the 14 calibration conditions), per pool.

Reads csv/learned_router.csv, csv/learned_router_union.csv (merged pool) and csv/liu_embedding.csv. For each pool the competitor bar is the BEST of its
variants on the 26 withheld conditions (8 for the learned router: 4 learners x 2 hyperparameter rules; for the
CNN, the embedding 1-NN and the softmax classifier of csv/liu_embedding.csv; the classifier is the best in every pool,
also against the k-NN and PCA readouts of csv/liu_embedding_readouts.csv). That choice is made after seeing the test results, so it
favours the competitors.

    python3 tools/paper_appendices/router_comparison_plot.py      # from the bundle root
"""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(os.path.dirname(__file__), "figures", "router_comparison.png")
lr = pd.concat([pd.read_csv(os.path.join(ROOT, "csv", f)) for f in ("learned_router.csv", "learned_router_union.csv")],
               ignore_index=True)
cnn = pd.read_csv(os.path.join(ROOT, "csv", "liu_embedding.csv"))
POOLS = [("classical_11", "Classical"), ("specialists_14", "Specialists"), ("sota_8", "General-purpose"),
         ("mixed_best_18", "Hybrid"), ("union_36", "Merged (36)")]
NOT_LEARNED = {"calibration-fixed", "D13 1-NN", "oracle"}


def best(df, pool):
    d = df[(df.pool == pool) & ~df.arm.isin(NOT_LEARNED)]
    return None if d.empty else d.loc[d.gain.idxmax()]


rows = []
for pool, label in POOLS:
    ref = cnn[(cnn.pool == pool) & (cnn.arm == "D13 1-NN")].iloc[0]
    rows.append((label, ref, best(lr, pool), best(cnn, pool)))

COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]          # validated categorical slots 1-3 (dataviz palette)
NAMES = ["D13 + 1-NN (paper)", "Learned router on D13 (best of 8 variants)",
         "CNN on pixels, Liu (best readout: softmax classifier)"]
fig, ax = plt.subplots(figsize=(11, 5.2))
fig.patch.set_facecolor("#fcfcfb"); ax.set_facecolor("#fcfcfb")
w, gap = 0.26, 0.02
for i, (label, ref, l, c) in enumerate(rows):
    for j, r in enumerate((ref, l, c)):
        x = i + (j - 1) * (w + gap)
        if r is None:
            ax.text(x, 0.05, "not run", rotation=90, ha="center", va="bottom", fontsize=8, color="#52514e")
            continue
        g, lo, hi = float(r.gain), float(r.lo), float(r.hi)
        ax.bar(x, g, w, color=COLORS[j], edgecolor="#fcfcfb", linewidth=2, zorder=2)
        ax.errorbar(x, g, yerr=[[g - lo], [hi - g]], fmt="none", ecolor="#3a3a38", elinewidth=1, capsize=3, zorder=3)
        sig = j > 0 and not (r.vs_router_lo <= 0 <= r.vs_router_hi)
        txt = f"{g:+.2f}" + ("*" if sig else "")
        ax.text(x, max(hi, 0) + 0.04, txt, ha="center", va="bottom", fontsize=8, color="#0b0b0b")
ax.axhline(0, color="#52514e", lw=0.8, zorder=1)
ax.set_xticks(range(len(rows))); ax.set_xticklabels([r[0] for r in rows], fontsize=10)
ax.set_ylabel("Routing gain over the fixed candidate (dB)\n26 withheld conditions, 95% interval", fontsize=9)
ax.grid(axis="y", color="#e4e3df", lw=0.6, zorder=0)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS], labels=NAMES, frameon=False,
          fontsize=9, loc="upper right", ncol=1)
ax.set_title("Same data, same folds, same test: the paper's router against learned alternatives", fontsize=11)
fig.text(0.01, 0.01, "* differs from D13 + 1-NN (95% paired interval excludes 0). Competitor bars are the best of "
         "their variants per pool, chosen after the test results were seen, which favours them.",
         fontsize=7.5, color="#52514e")
plt.tight_layout(rect=(0, 0.03, 1, 1)); plt.savefig(OUT, dpi=130, facecolor=fig.get_facecolor())
for label, ref, l, c in rows:
    f = lambda r: "-" if r is None else f"{r.arm} {r.gain:+.3f} (vs D13 {r.vs_router:+.3f} [{r.vs_router_lo:+.3f}, {r.vs_router_hi:+.3f}])"
    print(f"{label:16s} D13 {ref.gain:+.3f} | learned: {f(l)} | CNN: {f(c)}")
print(OUT)
