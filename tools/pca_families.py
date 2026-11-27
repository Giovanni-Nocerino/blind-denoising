#!/usr/bin/env python3
"""Project D13 onto its principal components and label every cell by noise family.

    python tools/pca_families.py

Writes csv/pca_families.csv (one row per benchmark cell: the first three component scores and
the family) and csv/pca_variance.csv (the variance each component explains). Figure 8 reads
those and recomputes nothing, which is the rule the rest of the figures follow.

The unit is the same cell the rest of the paper uses: one content domain, one photograph, one
condition. All 40 conditions are projected, the 14 calibration ones and the 26 held out, so the
cloud is the whole discrete benchmark rather than a subset of it.
"""
from __future__ import annotations
import os, sys
import numpy as np, pandas as pd

FINAL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(FINAL); sys.path.insert(0, os.path.join(FINAL, "lib"))
import loaders as L                                              # noqa: E402
import stats as S                                                # noqa: E402

F = L._fpcore()

#: Which conditions are mixtures is READ from fpcore, which declares each one by the names of its
#: two library components. fpcore's own comment records why: pattern-matching condition names is
#: how `speckle_15` once got classified as impulse noise. The primitive types below are likewise
#: an explicit map over the library and severity conditions, and the assertions fail loudly if the
#: condition set ever moves underneath this file.
MIX = "Mixtures"
TYPE = {
    "gaussian_15": "Gaussian",   "gaussian_25": "Gaussian",   "gaussian_50": "Gaussian",
    "laplacian_25": "Laplacian", "uniform_25": "Uniform",
    "poisson_30": "Poisson",     "poisson_10": "Poisson",
    "speckle_10": "Speckle",     "speckle_20": "Speckle",
    "sp_5pct": "Impulse",        "corr_gauss": "Correlated Gaussian",
    "banding": "Banding",        "aniso_h": "Anisotropic",    "annular_mid": "Annular",
    "gaussian_35": "Gaussian",   "poisson_20": "Poisson",     "speckle_15": "Speckle",
    "sp_8pct": "Impulse",
    "corr_gauss_l5": "Correlated Gaussian", "corr_gauss_l8": "Correlated Gaussian",
    "banding_p14": "Banding",    "banding_vert": "Banding",
    "aniso_v": "Anisotropic",    "aniso_h_long": "Anisotropic",
    "annular_lo": "Annular",     "annular_hi": "Annular",
}
ORDER = ["Gaussian", "Laplacian", "Uniform", "Poisson", "Speckle", "Impulse",
         "Correlated Gaussian", "Banding", "Anisotropic", "Annular"]


def main():
    D = L.load_discrete()                       # scale="log": the deploy transform
    Z, conds = D["Z"], [str(c) for c in D["conds"]]
    mix_names = set(F.MIXTURE_COMPONENTS)
    assert set(TYPE) == set(F.LIBRARY) | set(F.SEVERITY), "primitive map out of step with fpcore"
    assert set(TYPE).isdisjoint(mix_names), "a condition is both primitive and mixture"
    assert set(conds) == set(TYPE) | mix_names, "loaded conditions differ from fpcore"
    assert set(TYPE.values()) == set(ORDER), "a display type is unused or undeclared"

    fam = np.array([MIX if c in mix_names else TYPE[c] for c in conds])
    nd, nc, ni, _ = Z.shape
    X = Z.reshape(-1, Z.shape[-1])
    Xs = (X - X.mean(0)) / X.std(0)             # standardized: marg_var would own PC1 otherwise
    Xc = Xs - Xs.mean(0)
    _, sv, Vt = np.linalg.svd(Xc, full_matrices=False)
    #: SVD signs are arbitrary. Orient each component by its largest-magnitude loading so the
    #: projection, and therefore the figure, is identical on every machine.
    Vt = Vt * np.sign(Vt[np.arange(len(Vt)), np.abs(Vt).argmax(1)])[:, None]
    PC = Xc @ Vt[:3].T
    ev = sv ** 2 / (sv ** 2).sum()

    dom = np.repeat(np.arange(nd), nc * ni)
    con = np.tile(np.repeat(np.arange(nc), ni), nd)
    img = np.tile(np.arange(ni), nd * nc)
    out = pd.DataFrame(dict(domain=[str(D["domains"][d]) for d in dom],
                            condition=[conds[c] for c in con], image=img,
                            family=fam[con], calibration=np.isin(con, D["lib"]),
                            pc1=PC[:, 0], pc2=PC[:, 1], pc3=PC[:, 2]))
    out.to_csv(os.path.join("csv", "pca_families.csv"), index=False)
    S.write(pd.DataFrame(dict(component=[f"PC{i+1}" for i in range(5)],
                              explained_variance=ev[:5])), "pca_variance", float_format="%.4f")
    print(f"{len(out):,} cells, {len(conds)} conditions ({len(mix_names)} mixtures)")
    print("explained variance:", ", ".join(f"PC{i+1} {100*ev[i]:.1f}%" for i in range(3)))
    print("written to csv/pca_families.csv and csv/pca_variance.csv")


if __name__ == "__main__":
    main()
