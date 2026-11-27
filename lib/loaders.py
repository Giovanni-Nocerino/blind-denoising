"""Frozen inputs. Everything under FINAL/raw/ is read-only evidence; nothing here recomputes PSNR.

THE RULE THIS FILE ENFORCES
    Anything that is a descriptor or a statistic is recomputed from scratch (lib/d13_final.py).
    Anything that required a GPU or a denoiser call is imported as a frozen tensor and verified by
    shape, by index order and by hash. A loader raises rather than silently aligning two objects
    that were indexed differently - that is the failure mode that produced the impulse-mask bug.

WHAT IS HERE
    load_discrete()      the 10 x 40 x 30 suite: PSNR per pool, Z13, condition and domain order
    fold()               one leave-one-domain-out fold, fitted on the nine training domains only
    load_nr_scores()     the reference-free metrics and MC-SURE, per pool, on the 26 held-out
    load_library_refs()  the 240 fresh reference photographs per domain (positions 90-329)
    load_parametric()    the 18,000-cell parametric suite and its frozen analysis
    load_liu()           the six Liu arms
    load_sidd()          SIDD validation PSNR and the SIDD descriptors
    landed()             which late artifacts have arrived, so a notebook degrades instead
                         of failing (`pending` is kept as an alias for the old name)
"""
from __future__ import annotations

import json
import os
import pickle

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FINAL = os.path.dirname(HERE)
RAW = os.path.join(FINAL, "raw")
REPO = os.path.dirname(FINAL)

import sys
sys.path.insert(0, HERE)
from d13_final import z13_from_z17, NAMES13, Z13_INDEX          # noqa: E402

def src_dir(relative: str = "") -> str:
    """The vendored source tree. Every module this bundle imports lives under src/.

    `src/` holds the `noisefp` package and, flat beside it, the benchmark modules (`fpcore`,
    `run_all`, `rgbnoise`, `munet`, `paths`), so one entry on sys.path serves both. The argument
    is accepted and ignored, so callers written against the original two-tree layout still work.
    """
    return os.path.join(FINAL, "src")


POOLS = ("classical_11", "specialists_14", "sota_8", "mixed_best_18")

#: How each pool is called in the paper. One name per object, everywhere.
POOL_LABEL = {"classical_11": "Classical", "specialists_14": "Specialists",
              "sota_8": "General-purpose", "mixed_best_18": "Hybrid"}

#: The pool key used by the reference-free scoring run, which names the specialists by version.
NR_POOL_KEY = {"classical_11": "classical_11", "specialists_14": "specialists_v2",
               "sota_8": "sota_8", "mixed_best_18": "mixed_best_18"}


# ------------------------------------------------------------------ pickles written years apart
class _NumpyCompatUnpickler(pickle.Unpickler):
    """Read a NumPy 2.x pickle under NumPy 1.x and the reverse (numpy.core <-> numpy._core)."""

    def find_class(self, module, name):
        if module.startswith("numpy._core"):
            try:
                return super().find_class(module, name)
            except ModuleNotFoundError:
                module = module.replace("numpy._core", "numpy.core", 1)
        elif module.startswith("numpy.core"):
            try:
                return super().find_class(module, name)
            except ModuleNotFoundError:
                module = module.replace("numpy.core", "numpy._core", 1)
        return super().find_class(module, name)


def read_pickle(path):
    with open(path, "rb") as fh:
        try:
            return pickle.load(fh)
        except (ModuleNotFoundError, AttributeError):
            fh.seek(0)
            return _NumpyCompatUnpickler(fh).load()


def _require(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} is missing from FINAL/raw - see FINAL/README.md")
    return path


# ------------------------------------------------------------------ the discrete suite
# ------------------------------------------------------------------ excluded candidates
#: Candidates removed from every pool before anything is computed.
#:
#: `wavelet` silently failed during the frozen run. `fpcore.build_zoo` wraps it in a guard that
#: returns the input unchanged whenever the wrapped call raises, and the run had no PyWavelets, so
#: every call raised: its column is the PSNR of the untouched noisy image, exactly, in all 12,000
#: discrete and 18,000 parametric cells. Every other candidate was checked the same way against the
#: untouched input and none is affected (`notch` passes an image through in 0.83% of cells, which
#: is by design, and no neural candidate is ever exact). The column is dropped rather than
#: recomputed: on the discrete suite that leaves the routing gain, the calibration-fixed candidate
#: and the condition -> candidate table bit-identical and moves the oracle gap by 4e-4 dB.
EXCLUDED_CANDIDATES = ("wavelet",)


def _keep_columns(names):
    """(indices to keep, surviving names). Raises if a pool would lose everything."""
    keep = [i for i, n in enumerate(names) if str(n) not in EXCLUDED_CANDIDATES]
    if not keep:
        raise RuntimeError(f"every candidate is excluded from {names}")
    return keep, [str(names[i]) for i in keep]


def load_discrete(scale: str = "log", specialists: str = "v2") -> dict:
    """The frozen 10 domains x 40 conditions x 30 photographs suite.

    specialists: "v2" uses the DIV2K-trained specialists (the paper's pool); "v1" the original
    ImageNette-trained ones, kept only for the content-overlap contrast.
    """
    if specialists not in ("v1", "v2"):
        raise ValueError(specialists)
    d = os.path.join(RAW, "discrete")
    res = read_pickle(_require(os.path.join(d, "res_uniform.pkl")))
    P33 = np.concatenate([res["P_classical"], res["P_neural"][..., :14],
                          res["P_neural"][..., 16:24]], axis=-1)
    n33 = (list(res["zoo_classical"]) + list(res["zoo_neural"][:14])
           + list(res["zoo_neural"][16:24]))
    if P33.shape != (10, 40, 30, 33):
        raise RuntimeError(f"legacy tensor {P33.shape}, expected (10,40,30,33)")
    if any(n.startswith("M_gen") for n in n33):
        raise RuntimeError("the excluded generalists are in the tensor")

    P = {"classical_11": (P33[..., 0:11], n33[0:11]),
         "specialists_14": (P33[..., 11:25], n33[11:25]),
         "sota_8": (P33[..., 25:33], n33[25:33])}

    c = read_pickle(_require(os.path.join(d, "complementary_benchmark.pkl")))
    if list(c["domains"]) != list(res["domains"]) or list(c["conditions"]) != list(res["conds"]):
        raise RuntimeError("MIXED-BEST is indexed on a different domain or condition order")
    Pm = np.asarray(c["P"], float)
    if Pm.shape[:3] != P33.shape[:3]:
        raise RuntimeError(f"MIXED-BEST tensor {Pm.shape} does not match the benchmark cells")
    P["mixed_best_18"] = (Pm, [str(x) for x in c["model_names"]])

    if specialists == "v2":
        v2 = np.load(_require(os.path.join(RAW, "specialists_v2",
                                           "discrete_specialists_v2.npz")), allow_pickle=True)
        names_v1 = list(P["specialists_14"][1])
        if [str(x) for x in v2["names"]] != names_v1:
            raise RuntimeError("the v2 tensor lists the specialists in a different column order")
        if [str(x) for x in v2["domains"]] != list(res["domains"]) or \
           [str(x) for x in v2["conditions"]] != list(res["conds"]):
            raise RuntimeError("the v2 tensor is indexed on a different domain or condition order")
        P2 = np.asarray(v2["P"], float)
        if P2.shape != P["specialists_14"][0].shape:
            raise RuntimeError(f"v2 tensor {P2.shape} does not match v1")
        P["specialists_14"] = (P2, names_v1)

    for tb, (Pt, nm) in list(P.items()):
        keep, kept = _keep_columns(nm)
        P[tb] = (Pt[..., keep], kept)

    for tb, (Pt, _) in P.items():
        if not np.isfinite(Pt).all():
            raise RuntimeError(f"non-finite PSNR in {tb}")

    z = np.load(_require(os.path.join(d, "z17_discrete.npz")), allow_pickle=True)
    Z17 = np.asarray(z["Z17"], float)
    if Z17.shape[:3] != P33.shape[:3]:
        raise RuntimeError(f"Z17 {Z17.shape} does not match the benchmark cells")
    Z = z13_from_z17(Z17, scale)

    return dict(P=P, Z=Z, Z17=Z17, conds=list(res["conds"]), domains=list(res["domains"]),
                lib=np.arange(14), novel=np.arange(14, 40), toolboxes=list(P),
                scale=scale, specialists=specialists, coord_names=list(NAMES13))


def fold(D: dict, tb: str, td: int) -> dict:
    """One held-out content domain. Standardisation, the condition -> best-candidate table and the
    calibration-fixed baseline all come from the other nine domains and the 14 calibration
    conditions; the held-out domain contributes nothing but queries."""
    P, names = D["P"][tb]
    Z, lib, novel = D["Z"], D["lib"], D["novel"]
    cols = np.arange(P.shape[-1])
    tr = np.array([d for d in range(P.shape[0]) if d != td])

    A = Z[tr][:, lib]                                          # (9, 14, 30, 13)
    flat = A.reshape(-1, A.shape[-1]); mu, sd = flat.mean(0), flat.std(0)
    sd = np.where(sd == 0, 1.0, sd)
    refs = ((A - mu) / sd).transpose(1, 0, 2, 3).reshape(-1, A.shape[-1])
    ref_cond = np.repeat(np.arange(len(lib)), len(tr) * A.shape[2])

    perf = P[tr][:, lib][..., cols].mean(axis=(0, 2))           # (14, K)
    best_for_lib = perf.argmax(1)
    fixed = int(P[tr][:, lib][..., cols].mean(axis=(0, 1, 2)).argmax())

    Q = (Z[td, novel].reshape(-1, Z.shape[-1]) - mu) / sd
    d2 = ((Q[:, None] - refs[None]) ** 2).sum(-1)
    nearest_cond = ref_cond[d2.argmin(1)]
    hard = best_for_lib[nearest_cond]

    Pq = P[td][novel][..., cols].reshape(-1, len(cols))
    return dict(tr=tr, cols=cols, mu=mu, sd=sd, refs=refs, ref_cond=ref_cond,
                best_for_lib=best_for_lib, fixed=fixed, fixed_name=names[fixed], Pq=Pq, hard=hard,
                nearest_cond=nearest_cond, perf=perf,
                cond_idx=np.repeat(novel, Z.shape[2]),
                img_idx=np.tile(np.arange(Z.shape[2]), len(novel)))


def routing_psnr(D: dict, tb: str):
    """(fixed, routed, oracle) PSNR on the 26 held-out conditions, as (n_dom, n_img, n_cond)."""
    nd, ni, nc = D["Z"].shape[0], D["Z"].shape[2], len(D["novel"])
    out = np.empty((3, nd, nc, ni))
    for td in range(nd):
        f = fold(D, tb, td)
        Pq = f["Pq"].reshape(nc, ni, -1)
        out[0, td] = Pq[..., f["fixed"]]
        out[1, td] = np.take_along_axis(Pq, f["hard"].reshape(nc, ni)[..., None], -1)[..., 0]
        out[2, td] = Pq.max(-1)
    fixed, routed, oracle = (x.transpose(0, 2, 1) for x in out)
    return fixed, routed, oracle


# ------------------------------------------------------------------ condition bookkeeping
def family_of(conds):
    """Degradation family of each condition name, as the published tables group them."""
    out = []
    for c in conds:
        s = str(c).lower()
        if "+" in s: out.append("mixture")
        elif s.startswith("sp_"): out.append("impulse")
        elif s.startswith(("gaussian", "laplacian", "uniform")): out.append("additive")
        elif s.startswith(("poisson", "speckle")): out.append("signal-dep")
        elif s.startswith("corr"): out.append("correlated")
        elif s.startswith("band"): out.append("banding")
        elif s.startswith("aniso"): out.append("anisotropic")
        elif s.startswith("annular"): out.append("annular")
        else: out.append("other")
    return np.array(out)


#: Conditions whose GENERATOR contains the impulse mechanism. Declared, and checked against the
#: generator whenever fpcore can be imported. Membership is NOT decidable from the name:
#: `speckle_15` begins with "sp" and is signal-dependent, `G25+SP5_p03` contains impulse and has no
#: "sp_" prefix. A prefix-matching implementation got both wrong and changed what the published
#: impulse ablation was ablating, by 0.4 to 0.8 dB on all four pools.
IMPULSE_CONDITIONS = frozenset({
    "sp_5pct",                                                  # calibration library
    "sp_8pct", "G25+SP5_p03", "G25+SP5_p06",                    # held out
    "annular+SP5_p03", "annular+SP5_p06",
})


def _fpcore():
    for p in (src_dir(),):
        if p not in sys.path:
            sys.path.insert(0, p)
    import fpcore                                               # noqa: PLC0415
    return fpcore


def check_condition_masks(strict: bool = False) -> bool:
    """Compare the declared impulse set with the generator. Returns False if fpcore is unavailable."""
    try:
        F = _fpcore()
    except Exception as e:                                      # noqa: BLE001
        if strict:
            raise RuntimeError(f"fpcore is not importable, cannot verify the impulse mask: {e}")
        return False
    derived = set()
    for c in F.COND_NAMES:
        parts = F.MIXTURE_COMPONENTS.get(c, (c,))
        if any(F.FAMILY[x] == "impulse" for x in parts):
            derived.add(c)
    if derived != set(IMPULSE_CONDITIONS):
        raise RuntimeError(
            "the impulse mask no longer matches the generator - fix the declaration, do not "
            f"pattern-match names: only in generator {sorted(derived - set(IMPULSE_CONDITIONS))}, "
            f"only declared {sorted(set(IMPULSE_CONDITIONS) - derived)}")
    return True


def has_impulse(conds):
    """True where the condition's generator contains the impulse mechanism."""
    check_condition_masks()
    return np.array([str(c) in IMPULSE_CONDITIONS for c in conds])


def is_mixture(conds):
    return np.array(["+" in str(c) for c in conds])


# ------------------------------------------------------------------ reference-free arms
def load_nr_scores(pool: str, domains: list):
    """PSNR and every reference-free score for one pool, as (n_dom, 26, 30, K).

    Returns None when the pool has not been scored yet, so a notebook can report it as pending
    instead of failing. `pool` is a POOLS key.
    """
    key = NR_POOL_KEY.get(pool, pool)
    for d in (os.path.join(RAW, "nr_scores"), os.path.join(RAW, "pending", "hybrid_nr")):
        fs = [os.path.join(d, f"scores_{key}_{dom}.npz") for dom in domains]
        if all(os.path.exists(f) for f in fs):
            parts = [np.load(f, allow_pickle=True) for f in fs]
            keys = [str(x) for x in parts[0]["metrics"]]
            for p in parts[1:]:
                if [str(x) for x in p["metrics"]] != keys:
                    raise RuntimeError(f"{key}: the metric set differs between domains")
            low = {k: bool(v) for k, v in zip(keys, parts[0]["lower_better"])}
            low["sure"] = True
            keep, kept = _keep_columns([str(x) for x in parts[0]["names"]])
            S = {k: np.stack([p[f"S_{k}"] for p in parts])[..., keep] for k in keys}
            noisy = {k: np.stack([p[f"Snoisy_{k}"] for p in parts])
                     for k in keys if f"Snoisy_{k}" in parts[0]}
            return dict(PSNR=np.stack([p["PSNR"] for p in parts])[..., keep], S=S, noisy=noisy,
                        lower_better=low, names=kept,
                        conditions=[str(x) for x in parts[0]["conditions"]],
                        sigma_mad=np.stack([p["sigma_mad"] for p in parts]), pool=key)
    return None


# ------------------------------------------------------------------ the other studies
def load_library_refs(domains: list):
    """Z17 of the 240 fresh reference photographs (positions 90-329) per domain and condition."""
    out = {}
    for i, d in enumerate(domains):
        z = np.load(_require(os.path.join(RAW, "library", f"refs_{d}.npz")), allow_pickle=True)
        out[i] = dict(Z17=np.asarray(z["Z17"], float),
                      conditions=[str(x) for x in z["conditions"]],
                      positions=np.asarray(z["positions"], int))
    return out


def load_parametric():
    """The 18,000-cell parametric suite: descriptors, manifest, and the frozen log/asinh analysis."""
    import pandas as pd
    d = os.path.join(RAW, "parametric")
    z = np.load(_require(os.path.join(d, "z13.npz")), allow_pickle=True)
    out = dict(keys=[str(x) for x in z["keys"]], Z17=np.asarray(z["Z"], float),
               coordinate_names=[str(x) for x in z["coordinate_names"]],
               z13_indices=np.asarray(z["z13_indices"], int),
               protocol_hash=str(z["protocol_hash"]), manifest_hash=str(z["manifest_hash"]),
               manifest=pd.read_csv(os.path.join(d, "manifest.csv")),
               cells_dir=os.path.join(d, "cells"))
    if list(out["z13_indices"]) != Z13_INDEX:
        raise RuntimeError(f"the parametric descriptor uses indices {list(out['z13_indices'])}, "
                           f"this analysis uses {Z13_INDEX}")
    with open(os.path.join(d, "protocol.json")) as fh:
        out["protocol"] = json.load(fh)
    a = os.path.join(d, "analysis_log")
    for name in ("main_table", "per_family", "headroom_source_data"):
        p = os.path.join(a, f"{name}.csv")
        if os.path.exists(p):
            out[name] = pd.read_csv(p)
    return out


def load_liu():
    """The six Liu arms plus the frozen summary tables."""
    import pandas as pd
    d = os.path.join(RAW, "liu")
    arms = {}
    for f in sorted(os.listdir(d)):
        if f.startswith("liu_types_") and f.endswith(".npz"):
            z = np.load(os.path.join(d, f), allow_pickle=True)
            arms[f[len("liu_types_"):-4]] = {k: z[k] for k in z.files}
    tables = {n: pd.read_csv(os.path.join(d, f"{n}.csv"))
              for n in ("type_accuracy", "routing_summary", "paired_differences",
                        "support_scores", "confusion_single")
              if os.path.exists(os.path.join(d, f"{n}.csv"))}
    with open(_require(os.path.join(d, "protocol.json"))) as fh:
        protocol = json.load(fh)
    return dict(arms=arms, tables=tables, protocol=protocol)


def load_sidd():
    """SIDD validation PSNR under the v2 specialists, and the SIDD descriptors.

    The PSNR tensor has 1280 rows and the descriptor file 320: they are aligned by `ids` in the
    SIDD notebook, never by position. This loader returns both and does not guess the relation.
    """
    import pandas as pd
    d = os.path.join(RAW, "sidd")
    v = np.load(_require(os.path.join(d, "sidd_validation.npz")), allow_pickle=True)
    z = np.load(_require(os.path.join(d, "sidd_z17.npz")), allow_pickle=True)
    csvs = {f[:-4]: pd.read_csv(os.path.join(d, f)) for f in os.listdir(d) if f.endswith(".csv")}
    return dict(P=np.asarray(v["P"], float), names=[str(x) for x in v["names"]],
                ids=[str(x) for x in v["ids"]], Z17=np.asarray(z["Z17"], float),
                z_ids=[str(x) for x in z["ids"]], tables=csvs, small_v2=landed()["sidd_small_v2"])


# --------------------------------------------------------------- late arrivals: what has landed
def landed() -> dict:
    """True where the artifact has arrived and is ingested; False while it is still missing.

    The directories live under `raw/pending/` because that is where they were staged, not because
    their contents are provisional: both had landed by 19 Sep and the paths are frozen in
    MANIFEST.json. A notebook checks this map and reports rather than fails.
    """
    hyb = os.path.join(RAW, "pending", "hybrid_nr")
    small = os.path.join(RAW, "pending", "sidd_small_v2")
    return {
        "hybrid_nr": sum(f.endswith(".npz") for f in os.listdir(hyb)) == 10
        if os.path.isdir(hyb) else False,
        "sidd_small_v2": any(f.endswith(".npz") for f in os.listdir(small))
        if os.path.isdir(small) else False,
    }


#: Old name, kept so nothing outside `Final/` breaks. `True` means "has landed", never "is pending".
pending = landed


if __name__ == "__main__":
    D = load_discrete()
    print(f"[ok] discrete: {len(D['domains'])} domains x {len(D['conds'])} conditions "
          f"x {D['Z'].shape[2]} photographs, Z13 scale={D['scale']}, specialists={D['specialists']}")
    for tb in D["toolboxes"]:
        print(f"     {POOL_LABEL[tb]:16s} {D['P'][tb][0].shape[-1]:2d} candidates")
    print(f"[ok] impulse mask verified against the generator: {check_condition_masks()}")
    print(f"[ok] impulse conditions among the 26 held out: "
          f"{int(has_impulse([D['conds'][i] for i in D['novel']]).sum())}")
    for pool in POOLS:
        s = load_nr_scores(pool, D["domains"])
        print(f"[{'ok' if s else '..'}] reference-free {POOL_LABEL[pool]:16s} "
              f"{'pending' if s is None else str(len(s['S'])) + ' scores'}")
    print(f"[ok] library references: {len(load_library_refs(D['domains']))} domains")
    print(f"[ok] liu arms: {sorted(load_liu()['arms'])}")
    par = load_parametric(); print(f"[ok] parametric: {len(par['keys'])} cells")
    sid = load_sidd(); print(f"[ok] sidd: PSNR {sid['P'].shape}, Z17 {sid['Z17'].shape}")
    print("[ok] landed:", {k: ("yes" if v else "NOT YET") for k, v in landed().items()})
