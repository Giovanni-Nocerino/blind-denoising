"""Plot the existing B1 primitive-family hard-versus-anchored results."""
from __future__ import annotations

import argparse
import os
import numpy as np


COLORS = {"Operators": "#0072B2", "Specialists": "#D55E00",
          "Hybrid": "#009E73", "Pretrained": "#CC79A7"}
FILES = {"classical_11": "Operators", "specialists_14": "Specialists",
         "mixed_best_18": "Hybrid", "sota_8": "Pretrained"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=(
        "zerotrain_zoo/results/toolbox_in_submission/p0p1_extended/"
        "anchored_pairwise_by_family.csv"))
    ap.add_argument("--out", default="rewrite/outputs/sec6_b1")
    args = ap.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    os.makedirs(args.out, exist_ok=True)
    raw = pd.read_csv(args.source)
    raw = raw[raw.method.isin(["hard", "hard_fixed_niqe"])]
    wide = raw.pivot(index=["toolbox", "primitive"], columns="method",
                     values="gain_dB").reset_index()
    wide["toolbox"] = wide.toolbox.map(FILES)
    wide = wide.rename(columns={"primitive": "family", "hard_fixed_niqe": "anchored",
                                "hard": "hard_gain_db"})
    wide["anchored_gain_db"] = wide.pop("anchored")
    assert wide.toolbox.notna().all() and len(wide) == 32
    assert (wide.groupby("toolbox").size() == 8).all()
    wide.to_csv(os.path.join(args.out, "b1_hard_vs_anchored_source.csv"), index=False)

    families = sorted(wide.family.unique())
    fig, axes = plt.subplots(1, 4, figsize=(12.7, 4.4), sharey=True)
    y = np.arange(len(families))
    for ax, toolbox in zip(axes, ("Operators", "Specialists", "Hybrid", "Pretrained")):
        s = wide[wide.toolbox == toolbox].set_index("family").loc[families]
        ax.axvline(0, color="#333333", lw=.8)
        ax.plot(s.hard_gain_db, y, "o", ms=3.7, color=COLORS[toolbox], label="hard")
        ax.plot(s.anchored_gain_db, y, "x", ms=4.2, color="#333333", label="anchored")
        for yi, (_, row) in enumerate(s.iterrows()):
            ax.plot([row.hard_gain_db, row.anchored_gain_db], [yi, yi],
                    color="#bbbbbb", lw=.7)
        ax.set_title(toolbox, fontsize=8.5)
        ax.set_xlabel("gain over fixed (dB)")
        ax.grid(axis="x", alpha=.16)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(y, families)
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Hard versus anchored - traditional non-parametric benchmark", fontsize=9)
    fig.tight_layout()
    base = os.path.join(args.out, "fig_b1_hard_vs_anchored")
    fig.savefig(base + ".pdf")
    fig.savefig(base + ".png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
