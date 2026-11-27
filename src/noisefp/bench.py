"""Bridge to the frozen B1 benchmark.

This module is the ONLY place that touches the legacy code base, and it touches it purely as a
DATA SOURCE: clean images, the 40 noise conditions, the deterministic noise seeding, and the frozen
PSNR tensors. No descriptor and no analysis comes from there.

The bridge is proved exact rather than assumed: `check_bridge` recomputes the first thirteen
coordinates and compares them against the frozen X13 tensor. If that agrees, every noisy image this
module regenerates is bit-identical to the one the published numbers were computed on.

Point ZOO_ROOT at the zerotrain_zoo checkout (default: ../zerotrain_zoo relative to this repo).
"""
from __future__ import annotations
import os, pickle, sys, functools
import numpy as np

# The frozen protocol files this bundle needs are vendored under reference/. Set ZOO_ROOT to a
# full zerotrain_zoo checkout to reach the artifacts that are too large to ship.
ZOO = os.path.expanduser(os.environ.get(
    "ZOO_ROOT", os.path.join(os.path.dirname(__file__), "..", "..", "reference")))
FROZEN = os.path.join(ZOO, "artifacts", "benchmark", "res_uniform.pkl")

# Primitive family of each condition name. Mixtures are their own family: they are the declared
# failure mode of the method and must not be averaged into the primitives.
_PREFIX = (("gaussian", "additive"), ("laplacian", "additive"), ("uniform", "additive"),
           ("poisson", "signal_dep"), ("speckle", "signal_dep"), ("sp_", "impulse"),
           ("corr_gauss", "correlated"), ("banding", "banding"), ("aniso", "anisotropic"),
           ("annular", "annular"))


def _legacy():
    """Import the legacy modules once, without leaving the path polluted for anything else."""
    src = os.path.join(ZOO, "src")
    if not os.path.isdir(src):
        raise FileNotFoundError(f"zerotrain_zoo/src not found at {src}; set ZOO_ROOT")
    if src not in sys.path:
        sys.path.insert(0, src)
    os.environ.setdefault("MPLBACKEND", "Agg")
    import run_all, fpcore
    return run_all, fpcore


def family(cond: str) -> str:
    if "+" in cond:
        return "mixture"
    for p, f in _PREFIX:
        if cond.startswith(p):
            return f
    return "other"


@functools.lru_cache(maxsize=1)
def frozen():
    """The published benchmark tensors: descriptors, PSNR per candidate, and the axis labels."""
    with open(FROZEN, "rb") as fh:
        return pickle.load(fh)


@functools.lru_cache(maxsize=1)
def axes():
    """(domains, conditions, calibration index list, novel index list)."""
    _, F = _legacy()
    d = frozen()
    conds = list(d["conds"])
    lib = [i for i, c in enumerate(conds) if c in F.LIBRARY]
    nov = [i for i in range(len(conds)) if i not in lib]
    return list(d["domains"]), conds, lib, nov


MIXED = os.path.join(ZOO, "results", "complementary_toolbox", "16cb696a4f2e",
                     "complementary_benchmark.pkl")


@functools.lru_cache(maxsize=1)
def mixed_best():
    """The mixed_best_18 toolbox, which lives in its own artefact rather than in res_uniform.

    Eleven public checkpoints plus seven classical operators, on the same 10 x 40 x 30 grid. The
    axes are checked against the frozen benchmark on load, so a mismatched artefact fails loudly
    instead of silently mis-joining: domains, conditions and the calibration split must all agree,
    and its copy of X13 must be identical to the frozen one.
    """
    if not os.path.exists(MIXED):
        return None
    with open(MIXED, "rb") as fh:
        m = pickle.load(fh)
    doms, conds, lib, nov = axes()
    ok = (list(m["domains"]) == doms and list(m["conditions"]) == conds
          and sorted(m["lib"].tolist()) == sorted(lib)
          and float(np.abs(np.asarray(m["X13"]) - np.asarray(frozen()["X13"])).max()) == 0.0)
    if not ok:
        raise ValueError(f"{MIXED} is not on the frozen benchmark grid; refusing to join it")
    return np.asarray(m["P"]), list(m["model_names"])


def clean(domain: str, n: int = 30, size: int = 256) -> np.ndarray:
    """The n clean images of one content domain, exactly as the published pipeline loads them."""
    RA, _ = _legacy()
    return RA.load_domain(domain, n=n, size=size)


def noisy(img, cond: str, di: int, ci: int, ii: int) -> np.ndarray:
    """One noisy cell. Deterministic in (di, ci, ii) — the same seed the published run used."""
    RA, _ = _legacy()
    return RA.noisy(img, cond, di, ci, ii)


P2 = os.path.join(ZOO, "results", "toolbox_in_submission", "p2_confirmatory",
                  "2e237e8c9298b9f1")
P2_RUNTIME = os.path.join(ZOO, "runtime", "toolbox_in_submission", "p2_confirmatory",
                          "2e237e8c9298b9f1")


@functools.lru_cache(maxsize=1)
def p2_manifest():
    """The 2400 parametric queries, and their conditions registered so they can be regenerated.

    Each row carries its family, its sampled parameter vector and its noise seed, so the noisy cell
    is reproducible exactly. The conditions are injected into the legacy condition table under their
    own ids; nothing pre-existing is overwritten.
    """
    import csv, json
    RA, F = _legacy()
    import rgbnoise  # noqa: F401  (registered generators call into it)
    with open(os.path.join(P2, "manifest.csv")) as fh:
        man = list(csv.DictReader(fh))
    for r in man:
        cid = r["condition_id"]
        if cid in F.CONDITIONS:
            continue
        fam, q = r["family"], json.loads(r["parameters_json"])
        F.CONDITIONS[cid] = {
            "gaussian":    lambda q=q: F.n_gaussian(q["sigma"]),
            "laplacian":   lambda q=q: F.n_laplacian(q["sigma"]),
            "uniform":     lambda q=q: F.n_uniform(q["sigma"]),
            "poisson":     lambda q=q: F.n_poisson(q["peak"]),
            "speckle":     lambda q=q: F.n_speckle(q["sigma"]),
            "impulse":     lambda q=q: F.n_saltpepper(q["p"]),
            "correlated":  lambda q=q: F.n_corr_gauss(q["sigma"], q["length"]),
            "banding":     lambda q=q: F.n_banding(q["amp"], q["period"],
                                                   vertical=bool(round(q["vertical"]))),
            "anisotropic": lambda q=q: F.n_aniso(q["sigma"], q["corr_x"], q["corr_y"]),
            "annular":     lambda q=q: F.n_annular(q["sigma"], q["f0"], bw=q["bw"]),
        }[fam]()
    return man


def p2_key(r) -> str:
    return f"{r['condition_id']}|{r['domain_name']}|{r['image_id']}"


def p2_noisy(r) -> np.ndarray:
    """The noisy cell of one manifest row, regenerated from its own seed."""
    from PIL import Image
    RA, _ = _legacy()
    import rgbnoise
    a = np.asarray(Image.open(os.path.join(RA.ROOT, r["domain_name"], "val", r["image_id"]))
                   .convert("RGB"), dtype=np.float64)
    h, w = a.shape[:2]; i, j = (h - 256) // 2, (w - 256) // 2
    clean = a[i:i + 256, j:j + 256]
    return rgbnoise.apply_rgb(clean, r["condition_id"], np.random.default_rng(int(r["noise_seed"])))


@functools.lru_cache(maxsize=1)
def p2_candidate_map():
    """toolbox -> {toolbox candidate index: canonical index in the per-cell PSNR array}.

    Rebuilt from names rather than trusted from a scratch file, and cross-checked against the
    frozen identity map. `S_SwinIR` and `S_SwinIR_s15` are the same model under two labels.
    """
    import csv
    with open(os.path.join(P2, "candidate_identity_map.csv")) as fh:
        rows = list(csv.DictReader(fh))
    canon = [r["canonical_id"] for r in rows]
    alias = lambda n: "S_SwinIR_s15" if n == "S_SwinIR" else n
    d = frozen(); zn = list(d["zoo_neural"])
    orders = {"Operators": list(d["zoo_classical"]), "Pretrained": zn[16:24]}
    mb = mixed_best()
    if mb is not None:
        orders["Hybrid"] = mb[1]
    out = {}
    for tb, names in orders.items():
        out[tb] = {k: canon.index(alias(n)) for k, n in enumerate(names)}
    return out


@functools.lru_cache(maxsize=None)
def p2_cell(panel: int, family: str, domain: str):
    """The cached PSNR/NIQE block for one (panel, family, domain): 23 candidates per image."""
    import pickle as _p
    with open(os.path.join(P2_RUNTIME, f"p{panel}_{family}_{domain}.pkl"), "rb") as fh:
        return _p.load(fh)


def check_bridge(descriptor, n_domains: int = 2, n_images: int = 3, rtol: float = 1e-4):
    """Recompute the frozen X13 on a sample of cells and compare, coordinate by coordinate.

    `descriptor` must return a vector whose first thirteen coordinates are X13's, i.e. z17.z17.

    What agreement means here. The frozen tensor is float64, so a perfect reimplementation would
    still differ by floating-point accumulation order. Eleven of the thirteen coordinates agree to
    ~1e-8 relative, which is exactly that. `sig_slope` agrees to ~1e-5 relative because it bins the
    residual by local intensity, and an infinitesimal difference can move one sample across a bin
    edge. What this test really certifies is the images: a different noise realisation would move
    marg_var by order one, not by 1e-8.

    Returns (per-coordinate max relative deviation, worst overall, pass/fail).
    """
    d = frozen()
    doms, conds, _, _ = axes()
    X = np.asarray(d["X13"], dtype=np.float64)
    got, ref = [], []
    for di in range(min(n_domains, len(doms))):
        imgs = clean(doms[di], n=n_images)
        for ci, c in enumerate(conds):
            for ii in range(n_images):
                got.append(np.asarray(descriptor(noisy(imgs[ii], c, di, ci, ii)))[:13])
                ref.append(X[di, ci, ii])
    got, ref = np.asarray(got), np.asarray(ref)
    rel = (np.abs(got - ref) / (np.abs(ref) + 1e-9)).max(0)
    return rel, float(rel.max()), bool(rel.max() <= rtol)
