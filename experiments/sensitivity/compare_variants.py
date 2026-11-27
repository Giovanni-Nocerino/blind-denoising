"""Raw descriptor against deployment representation, cell by cell.

    python compare_variants.py        # writes comparison.csv and fig_raw_vs_deploy.pdf/.png

Both runs used the same forty photographs, the same generators, the same parameter ranges, the same
seeds and the same aggregation, so the two sensitivity matrices differ only where the descriptor
differs: coordinates 0 and 2, which the router reads as log(marg_var) and asinh(marg_kurt).
Everything else must be identical to machine precision, and the script checks that it is.
"""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TRANSFORMED = ["marg_var", "marg_kurt"]


def main():
    raw = pd.read_csv(os.path.join(HERE, "out_raw", "sensitivity.csv"), index_col=0)
    dep = pd.read_csv(os.path.join(HERE, "out_deploy", "sensitivity.csv"), index_col=0)
    if list(raw.index) != list(dep.index) or list(raw.columns) != list(dep.columns):
        raise SystemExit("the two runs are not on the same axes")

    untouched = [c for c in raw.index if c not in TRANSFORMED]
    slip = np.abs(raw.loc[untouched].values - dep.loc[untouched].values).max()
    print(f"untouched coordinates agree to {slip:.2e} (must be ~0)")
    if slip > 1e-9:
        raise SystemExit("coordinates that were not transformed disagree: the runs are not paired")

    rows = []
    for coord in raw.index:
        for par in raw.columns:
            r, d = float(raw.loc[coord, par]), float(dep.loc[coord, par])
            rows.append(dict(coordinate=coord, parameter=par, raw=round(r, 3), deploy=round(d, 3),
                             delta=round(d - r, 3),
                             transformed=coord in TRANSFORMED))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(HERE, "comparison.csv"), index=False)

    print("\n=== the two transformed coordinates, per parameter (noise-floor SD) ===")
    tab = pd.DataFrame({"raw": raw.loc[TRANSFORMED].T.round(2).stack(),
                        "deploy": dep.loc[TRANSFORMED].T.round(2).stack()})
    tab["delta"] = (tab["deploy"] - tab["raw"]).round(2)
    print(tab.unstack().to_string())

    print("\n=== parameter visibility: best coordinate in each variant ===")
    summary = pd.DataFrame({
        "raw best": raw.max(0).round(2), "raw coord": raw.idxmax(0),
        "deploy best": dep.max(0).round(2), "deploy coord": dep.idxmax(0)})
    summary["delta"] = (summary["deploy best"] - summary["raw best"]).round(2)
    summary = summary.sort_values("deploy best", ascending=False)
    print(summary.to_string())
    print(f"\nvisible at >3 SD: raw {(raw.max(0) > 3).sum()}/17, deploy {(dep.max(0) > 3).sum()}/17")

    for name, frame in (("raw", raw), ("deploy", dep)):
        js = os.path.join(HERE, f"out_{name}", "summary.json")
        if os.path.exists(js):
            s = json.load(open(js))
            print(f"{name:7s} effective rank {s['effective_rank']:.2f}/13, "
                  f"weakest {s['weakest_param']} at {s['weakest_param_sd']:.2f} SD")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    for ax, (title, M, kw) in zip(axes, [
            ("raw z13", raw, dict(cmap="Blues", vmin=0, vmax=13)),
            ("deployment representation", dep, dict(cmap="Blues", vmin=0, vmax=13)),
            ("deploy - raw", dep - raw, dict(cmap="RdBu_r", vmin=-6, vmax=6))]):
        im = ax.imshow(M.values, aspect="auto", **kw)
        ax.set_xticks(range(len(M.columns)))
        ax.set_xticklabels(M.columns, rotation=90, fontsize=7)
        ax.set_yticks(range(len(M.index)))
        ax.set_yticklabels(M.index, fontsize=7)
        ax.set_title(title, fontsize=10)
        fig.colorbar(im, ax=ax, shrink=.85)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"fig_raw_vs_deploy.{ext}"), dpi=150)
    print("\nwrote comparison.csv and fig_raw_vs_deploy.pdf/.png")


if __name__ == "__main__":
    main()
