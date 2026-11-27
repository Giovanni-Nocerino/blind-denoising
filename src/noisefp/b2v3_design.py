"""Parametric suite v3 - the protocol as code, and the single source of truth for the design.

    python -m noisefp.b2v3_design --out outputs/b2v3

This module builds and freezes the manifest. It is pure CPU, executes no denoiser, and reads no
result of any kind. Every later stage (generation, descriptors, analysis) imports its tables from
here rather than restating them, so there is exactly one place where the design lives.

DESIGN, from the v3 protocol and not negotiable inside this script:
  * ten primitive families, one shift axis each, swept over six stratified levels; every other
    parameter of the family is held at the nominal declared in `noisefp.synth.FAMILIES`;
  * thirty fresh photographs per content domain at sorted positions 31-60 of the domain's val/
    directory, disjoint from the thirty positions 1-30 that the discrete suite uses;
  * those thirty are split once by identity into a calibration half and a test half; references
    always come from the calibration half, queries always from the test half;
  * levels and photographs are FULLY CROSSED: every level is evaluated on all thirty photographs,
    so no comparison between levels is contaminated by a change of content;
  * no mixtures.

  10 domains x 10 families x 6 levels x 30 photographs = 18,000 cells.

The three splits are pre-declared here and written into the manifest BEFORE anything is generated,
which is what makes them confirmatory rather than exploratory.

RGB CHANNEL CONVENTION. Noise is generated through `rgbnoise.apply_rgb`, which decides the channel
convention from the condition NAME: names starting with `sp_` or `banding` get one 2-D realisation
shared across the three channels, everything else gets independent per-channel fields. The protocol
fixes `condition_id` as f"{family}_v3L{level}", and "impulse_v3L1" does not start with `sp_`, so the
id the protocol mandates cannot also be the key that selects the convention. The id is therefore
kept exactly as the protocol declares it and used everywhere as identity, while a separate
`generator_condition_key` - `sp_v3L{level}` for the impulse family, the condition id itself for the
other nine - is what gets registered in `fpcore.CONDITIONS` and handed to `apply_rgb`. The resolved
convention is asserted per condition rather than assumed.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, sys

import numpy as np

# ------------------------------------------------------------------ frozen constants
PROTOCOL_NAME = "parametric_suite_v3"
PROTOCOL_VERSION = 3

LEVEL_SEED = 20260910          # stratified parameter draw
SPLIT_SEED = 20260911          # calibration/test photograph identity split
NOISE_SEED_BASE = 20263000     # per-cell noise seeding
BOOTSTRAP_SEED = 20260912      # paired bootstrap in the analysis stage

N_LEVELS = 6
N_PHOTOS = 30                  # fresh photographs per content domain
N_CALIBRATION_PHOTOS = 15      # the rest are the test half
DISCRETE_N_IMAGES = 30         # sorted positions 1-30 belong to the discrete suite
IMAGE_SIZE = 256
N_BOOT = 2000

FAMILY_ORDER = ["gaussian", "laplacian", "uniform", "poisson", "speckle", "impulse",
                "correlated", "banding", "anisotropic", "annular"]

#: The swept parameter of each family. One shift axis per family, so the level index means exactly
#: one thing, which is what the interpolation / extrapolation endpoints require.
SHIFT_AXIS = {"gaussian": "sigma", "laplacian": "sigma", "uniform": "sigma", "poisson": "peak",
              "speckle": "sigma", "impulse": "p", "correlated": "length", "banding": "period",
              "anisotropic": "corr_x", "annular": "f0"}

#: Every other parameter of the family, held fixed at its nominal. Fixing rather than randomising
#: the nuisance parameters is deliberate. The values are asserted equal to the nominals declared in
#: `synth.FAMILIES` rather than retyped as independent truth.
NUISANCE = {"gaussian": {}, "laplacian": {}, "uniform": {}, "poisson": {}, "speckle": {},
            "impulse": {}, "correlated": {"sigma": 25.0},
            "banding": {"amp": 20.0, "orient": 0.0},
            "anisotropic": {"sigma": 25.0, "corr_y": 1.0},
            "annular": {"sigma": 25.0, "bw": 0.04}}

#: The shift-axis ranges the protocol states. Asserted equal to `synth.FAMILIES`, which is where
#: they actually come from, so the sensitivity experiment of the paper and this suite are provably
#: talking about the same parameter space.
DECLARED_RANGE = {"gaussian": (10.0, 50.0), "laplacian": (10.0, 50.0), "uniform": (10.0, 50.0),
                  "poisson": (8.0, 60.0), "speckle": (0.04, 0.25), "impulse": (0.01, 0.12),
                  "correlated": (1.5, 8.0), "banding": (5.0, 30.0),
                  "anisotropic": (1.0, 16.0), "annular": (0.08, 0.42)}

#: Pre-declared splits. Level index L runs 1..6 low to high along the shift axis.
#:   S1 tests only 2 and 4 because level 6 is not bracketed by {1,3,5}.
#:   S2 and S3 mirror each other so that "routing generalises upward" and "high parameter values
#:   are easier" cannot be confused; any asymmetry between them is itself a finding.
SPLITS = {"S1": {"calibration": [1, 3, 5], "test": [2, 4],
                 "serves": "E1 interpolation"},
          "S2": {"calibration": [1, 2, 3], "test": [4, 5, 6],
                 "serves": "E2 extrapolation up"},
          "S3": {"calibration": [4, 5, 6], "test": [1, 2, 3],
                 "serves": "E2 extrapolation down, mirrored"}}
SPLIT_ORDER = ["S1", "S2", "S3"]

#: Toolboxes. The specialists are dropped from the paper entirely and never were in the parametric
#: candidate pool, so they do not appear. Names match `bench.p2_candidate_map`.
TOOLBOXES = {"Operators": "classical_11", "Pretrained": "sota_8", "Hybrid": "mixed_best_18"}
TOOLBOX_ORDER = ["Operators", "Pretrained", "Hybrid"]
EXPECTED_TOOLBOX_SIZE = {"Operators": 11, "Pretrained": 8, "Hybrid": 18}
EXPECTED_UNION_CANDIDATES = 23

#: `S_SwinIR` (sota_8) and `S_SwinIR_s15` (mixed_best_18) are the same checkpoint under two labels.
CANDIDATE_ALIASES = {"S_SwinIR": "S_SwinIR_s15"}

MANIFEST_COLUMNS = [
    "protocol_version", "protocol_hash", "family", "shift_axis", "level", "param_value",
    "nuisance_json", "condition_id", "domain", "domain_name", "image_id", "image_path",
    "image_half", "noise_seed", "generator", "generator_module_sha256",
    "split_S1", "split_S2", "split_S3", "disjoint_from_discrete_images",
    # derived, kept in the file so every consumer joins on written values rather than recomputing
    "parameters_json", "generator_condition_key", "rgb_convention",
]


# ------------------------------------------------------------------ small utilities
def sha256_obj(o) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, default=str).encode()).hexdigest()


def sha256_file(path, block=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def zoo_root() -> str:
    from noisefp import bench
    return bench.ZOO


def repo_relative(path: str) -> str:
    """Paths are stored relative to the repository root so they survive the laptop -> cluster move."""
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    p = os.path.abspath(path)
    return os.path.relpath(p, root)


def _legacy():
    """Import the legacy modules through the bench bridge, which owns ZOO_ROOT resolution."""
    from noisefp import bench
    src = os.path.join(bench.ZOO, "src")
    if not os.path.isdir(src):
        raise FileNotFoundError(f"zerotrain_zoo/src not found at {src}; set ZOO_ROOT")
    if src not in sys.path:
        sys.path.insert(0, src)
    os.environ.setdefault("MPLBACKEND", "Agg")
    import run_all, fpcore, rgbnoise
    return run_all, fpcore, rgbnoise


# ------------------------------------------------------------------ 1. parameter levels
def check_parameter_space():
    """The ranges and nominals are read from `synth.FAMILIES`, not retyped. This asserts it."""
    from noisefp import synth
    problems = []
    for fam in FAMILY_ORDER:
        if fam not in synth.FAMILIES:
            problems.append(f"{fam}: absent from synth.FAMILIES")
            continue
        axis = SHIFT_AXIS[fam]
        if axis not in synth.FAMILIES[fam]:
            problems.append(f"{fam}: shift axis {axis} absent from synth.FAMILIES[{fam}]")
            continue
        lo, hi = synth.FAMILIES[fam][axis][1]
        dlo, dhi = DECLARED_RANGE[fam]
        if abs(lo - dlo) > 1e-12 or abs(hi - dhi) > 1e-12:
            problems.append(f"{fam}.{axis}: synth range ({lo}, {hi}) != protocol ({dlo}, {dhi})")
        others = sorted(k for k in synth.FAMILIES[fam] if k != axis)
        if others != sorted(NUISANCE[fam]):
            problems.append(f"{fam}: nuisance parameters {sorted(NUISANCE[fam])} != {others}")
            continue
        for k in others:
            nominal = synth.FAMILIES[fam][k][0]
            if abs(float(NUISANCE[fam][k]) - float(nominal)) > 1e-12:
                problems.append(f"{fam}.{k}: held at {NUISANCE[fam][k]}, nominal is {nominal}")
    if problems:
        raise RuntimeError("parameter space disagrees with noisefp.synth.FAMILIES:\n  "
                           + "\n  ".join(problems))


def level_values(seed: int = LEVEL_SEED):
    """Six stratified draws per family: equal strata over the range, one uniform value in each.

    Continuous values - not round numbers a reviewer can call cherry-picked - but ordered and evenly
    spread, which is what the interpolation and extrapolation splits require.
    """
    check_parameter_space()
    from noisefp import synth
    out = {}
    for fi, fam in enumerate(FAMILY_ORDER):
        axis = SHIFT_AXIS[fam]
        lo, hi = synth.FAMILIES[fam][axis][1]
        edges = np.linspace(lo, hi, N_LEVELS + 1)
        rng = np.random.default_rng(seed + 1009 * fi)
        vals = [float(rng.uniform(edges[k], edges[k + 1])) for k in range(N_LEVELS)]
        if not all(vals[k] < vals[k + 1] for k in range(N_LEVELS - 1)):
            raise RuntimeError(f"{fam}: stratified draw is not strictly increasing")
        out[fam] = vals
    return out


def condition_id(family: str, level: int) -> str:
    return f"{family}_v3L{level}"


def generator_condition_key(family: str, level: int) -> str:
    """The name handed to `rgbnoise.apply_rgb`; see the RGB CHANNEL CONVENTION note at the top."""
    return f"sp_v3L{level}" if family == "impulse" else condition_id(family, level)


def params_of(family: str, value: float) -> dict:
    return {SHIFT_AXIS[family]: float(value), **{k: float(v) for k, v in NUISANCE[family].items()}}


def row_params(row) -> dict:
    """The full parameter tuple of a manifest row, composed from the columns the protocol requires."""
    p = {row["shift_axis"]: float(row["param_value"])}
    p.update({k: float(v) for k, v in json.loads(row["nuisance_json"]).items()})
    stored = json.loads(row["parameters_json"])
    if {k: float(v) for k, v in stored.items()} != p:
        raise RuntimeError(f"{row['condition_id']}: parameters_json disagrees with "
                           f"param_value + nuisance_json")
    return p


# ------------------------------------------------------------------ 2. photographs
def domain_dir(domain: str) -> str:
    RA, _, _ = _legacy()
    p = os.path.join(RA.ROOT, domain, "val")
    return p if os.path.isdir(p) else os.path.join(RA.ROOT, domain)


def photograph_inventory(domains, seed: int = SPLIT_SEED):
    """Thirty fresh photographs per domain at sorted positions 31-60, split 15/15 by identity.

    Returns {domain: {"files": [...30...], "half": {filename: "calibration"|"test"},
                      "discrete": [...30 identities the discrete suite uses...]}}.
    """
    out, table = {}, []
    for di, dom in enumerate(domains):
        p = domain_dir(dom)
        files = sorted(os.listdir(p))
        need = DISCRETE_N_IMAGES + N_PHOTOS
        if len(files) < need:
            raise RuntimeError(f"{dom}: {len(files)} files, needs at least {need} so that sorted "
                               f"positions {DISCRETE_N_IMAGES + 1}-{need} exist")
        discrete = files[:DISCRETE_N_IMAGES]
        fresh = files[DISCRETE_N_IMAGES:need]
        bad = [f for f in discrete + fresh if not f.lower().endswith((".jpeg", ".jpg", ".png"))]
        if bad:
            raise RuntimeError(f"{dom}: non-image entries inside the identity range: {bad[:5]}")
        if set(discrete) & set(fresh):
            raise RuntimeError(f"{dom}: fresh selection overlaps the discrete suite identities")
        rng = np.random.default_rng(seed + 1009 * di)
        order = rng.permutation(N_PHOTOS)
        calib = {fresh[i] for i in order[:N_CALIBRATION_PHOTOS]}
        half = {f: ("calibration" if f in calib else "test") for f in fresh}
        if sum(v == "calibration" for v in half.values()) != N_CALIBRATION_PHOTOS:
            raise RuntimeError(f"{dom}: identity split is not {N_CALIBRATION_PHOTOS}/"
                               f"{N_PHOTOS - N_CALIBRATION_PHOTOS}")
        out[dom] = {"files": fresh, "half": half, "discrete": discrete}
        table.append({"domain": dom, "total_files": len(files),
                      "discrete_first": discrete[0], "discrete_last": discrete[-1],
                      "fresh_first": fresh[0], "fresh_last": fresh[-1],
                      "calibration_half": N_CALIBRATION_PHOTOS,
                      "test_half": N_PHOTOS - N_CALIBRATION_PHOTOS})
    return out, table


# ------------------------------------------------------------------ 3. candidates
def union_candidates():
    """The 23 union candidate identities, by name, in the order the v2 suite fixed.

    Read from the frozen v1 protocol - the same source the v2 candidate identity map was built from
    - so the map carries over unchanged and nothing here is retyped from a report.
    """
    path = os.path.join(zoo_root(), "results", "toolbox_in_submission", "p0p1",
                        "confirmatory_protocol_v1.json")
    with open(path) as fh:
        ids = json.load(fh)["immutable_choices"]["candidate_ids"]
    for tb, legacy in TOOLBOXES.items():
        if legacy not in ids:
            raise KeyError(f"{legacy} ({tb}) missing from the frozen candidate identity map")
        if len(ids[legacy]) != EXPECTED_TOOLBOX_SIZE[tb]:
            raise ValueError(f"{tb}: {len(ids[legacy])} candidates, expected "
                             f"{EXPECTED_TOOLBOX_SIZE[tb]}")
    canon = lambda c: CANDIDATE_ALIASES.get(c, c)
    union = []
    for legacy in ["classical_11", "mixed_best_18", "sota_8"]:      # the v2 concatenation order
        for c in ids[legacy]:
            if canon(c) not in union:
                union.append(canon(c))
    if len(union) != EXPECTED_UNION_CANDIDATES:
        raise ValueError(f"union has {len(union)} candidates, expected "
                         f"{EXPECTED_UNION_CANDIDATES}")
    membership = {tb: [canon(c) for c in ids[legacy]] for tb, legacy in TOOLBOXES.items()}
    for tb, mem in membership.items():
        missing = [c for c in mem if c not in union]
        if missing:
            raise ValueError(f"{tb}: candidates absent from the union: {missing}")
        if len(set(mem)) != len(mem):
            raise ValueError(f"{tb}: duplicate candidate identities after aliasing")
    return union, membership


def toolbox_indices():
    """{toolbox: [canonical index, ...]} - by name, never by arithmetic."""
    union, membership = union_candidates()
    return {tb: [union.index(c) for c in membership[tb]] for tb in TOOLBOX_ORDER}


def cross_check_identity_map():
    """If the v2 identity map is on disk, the union order must reproduce it exactly."""
    from noisefp import bench
    path = os.path.join(bench.P2, "candidate_identity_map.csv")
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        frozen_order = [r["canonical_id"] for r in csv.DictReader(fh)]
    union, _ = union_candidates()
    if frozen_order != union:
        raise RuntimeError("the v3 union order does not reproduce the frozen v2 candidate identity "
                           f"map\n  v2: {frozen_order}\n  v3: {union}")
    return frozen_order


# ------------------------------------------------------------------ 4. protocol and manifest
def build_protocol(domains, levels, inventory):
    from noisefp import synth
    union, membership = union_candidates()
    protocol = {
        "protocol_name": PROTOCOL_NAME,
        "protocol_version": PROTOCOL_VERSION,
        "supersedes": "parametric suite v2, entirely",
        "endpoints": {
            "E1": "interpolation - parameter values the calibration panel brackets",
            "E2": "extrapolation - parameter values outside the calibrated range",
            "E3": "PRIMARY - the cost of coverage, gain(S1) - 0.5*[gain(S2) + gain(S3)]",
            "E4": "agreement with the discrete suite, which follows for free"},
        "families": FAMILY_ORDER,
        "shift_axis": SHIFT_AXIS,
        "nuisance_held_at": NUISANCE,
        "shift_axis_range": {f: list(synth.FAMILIES[f][SHIFT_AXIS[f]][1]) for f in FAMILY_ORDER},
        "parameter_source": "noisefp.synth.FAMILIES",
        "n_levels": N_LEVELS,
        "level_sampling_rule": ("the range is divided into six equal strata and one value is drawn "
                                "uniformly inside each stratum with a recorded seed; level index "
                                "L runs 1..6 low to high along the shift axis"),
        "level_values": {f: levels[f] for f in FAMILY_ORDER},
        "n_photographs_per_domain": N_PHOTOS,
        "photograph_rule": (f"sorted positions {DISCRETE_N_IMAGES + 1}-"
                            f"{DISCRETE_N_IMAGES + N_PHOTOS} of each domain's val/ directory, "
                            f"disjoint from the {DISCRETE_N_IMAGES} the discrete suite uses"),
        "photograph_identity_split": (f"{N_CALIBRATION_PHOTOS}/{N_PHOTOS - N_CALIBRATION_PHOTOS} "
                                      "calibration/test, drawn once per domain with a recorded "
                                      "seed and never changed between splits or endpoints; "
                                      "references always come from the calibration half, queries "
                                      "always from the test half"),
        "image_assignment": {d: {"calibration": sorted(f for f, h in inventory[d]["half"].items()
                                                       if h == "calibration"),
                                 "test": sorted(f for f, h in inventory[d]["half"].items()
                                                if h == "test")} for d in domains},
        "crossing": "levels and photographs are fully crossed; every level sees all 30 photographs",
        "mixtures": False,
        "domains": list(domains),
        "grid": {"domains": len(domains), "families": len(FAMILY_ORDER), "levels": N_LEVELS,
                 "photographs": N_PHOTOS,
                 "cells": len(domains) * len(FAMILY_ORDER) * N_LEVELS * N_PHOTOS},
        "splits": SPLITS,
        "toolboxes": {tb: {"legacy_name": TOOLBOXES[tb], "n": EXPECTED_TOOLBOX_SIZE[tb],
                           "members": membership[tb]} for tb in TOOLBOX_ORDER},
        "union_candidates": union,
        "specialists": "dropped from the paper entirely; never in the parametric candidate pool",
        "policy": {"name": "hard", "representation": "Z13", "denoiser_calls_per_query": 1,
                   "anchored": False, "niqe_selection": False, "hybrid": False,
                   "niqe_recorded_during_generation": True,
                   "niqe_in_any_primary_number": False},
        "estimation": ("within a split, calibration-best for each (family, level) is estimated on "
                       "the calibration-half photographs of the training domains of the fold; "
                       "fixed is the candidate with the best mean PSNR over the whole calibration "
                       "panel, same estimate; both are re-estimated per fold; nothing from the "
                       "discrete suite enters"),
        "statistics": {"resampling_unit": "content domain", "n_domains": len(domains),
                       "n_boot": N_BOOT, "paired": True,
                       "aggregation": "family-macro, ten families weighted equally",
                       "primary_endpoint": "E3", "multiplicity": (
                           "three splits x three toolboxes is nine numbers; E3 is the single "
                           "primary endpoint and everything else is descriptive")},
        "seeds": {"level": LEVEL_SEED, "split": SPLIT_SEED, "noise_base": NOISE_SEED_BASE,
                  "bootstrap": BOOTSTRAP_SEED},
        "prohibited_after_freeze": [
            "changing the Z13 hard policy or adding an anchored, NIQE or hybrid arm to the primary",
            "changing the shift axes, the held nuisance values or the parameter ranges",
            "changing the level count or the stratified draw",
            "changing the photograph positions or the identity split",
            "changing the split definitions or adding a fourth split",
            "adding mixtures", "adding or removing families",
            "changing the toolbox composition or the union candidate set",
            "choosing the headline endpoint after seeing the numbers"],
    }
    protocol["protocol_hash"] = sha256_obj(protocol)
    return protocol


def noise_seed(protocol_hash, level, family, domain, filename) -> int:
    key = f"{protocol_hash}|{level}|{family}|{domain}|{filename}".encode()
    return int(NOISE_SEED_BASE + int(hashlib.sha256(key).hexdigest()[:8], 16)) % (2 ** 32)


def build_manifest(domains, levels, inventory, protocol):
    _, F, rgbnoise = _legacy()
    fpcore_sha = sha256_file(os.path.join(zoo_root(), "src", "fpcore.py"))
    phash = protocol["protocol_hash"]
    split_of = {s: {"calibration": set(SPLITS[s]["calibration"]),
                    "test": set(SPLITS[s]["test"])} for s in SPLIT_ORDER}
    rows = []
    for fam in FAMILY_ORDER:
        for level in range(1, N_LEVELS + 1):
            value = levels[fam][level - 1]
            params = params_of(fam, value)
            cid = condition_id(fam, level)
            gkey = generator_condition_key(fam, level)
            shared = any(gkey.startswith(p) for p in rgbnoise.SHARED)
            if shared != (fam in ("impulse", "banding")):
                raise RuntimeError(f"{cid}: RGB convention resolves to shared={shared} through "
                                   f"generator key {gkey}; expected "
                                   f"{fam in ('impulse', 'banding')}")
            splits = {}
            for s in SPLIT_ORDER:
                if level in split_of[s]["calibration"]:
                    splits[f"split_{s}"] = "calibration"
                elif level in split_of[s]["test"]:
                    splits[f"split_{s}"] = "test"
                else:
                    splits[f"split_{s}"] = "unused"
            for di, dom in enumerate(domains):
                disc = set(inventory[dom]["discrete"])
                for img in inventory[dom]["files"]:
                    if img in disc:
                        raise RuntimeError(f"{dom}/{img} is a discrete-suite image identity")
                    rows.append({
                        "protocol_version": PROTOCOL_VERSION, "protocol_hash": phash,
                        "family": fam, "shift_axis": SHIFT_AXIS[fam], "level": level,
                        "param_value": float(value),
                        "nuisance_json": json.dumps(NUISANCE[fam], sort_keys=True),
                        "condition_id": cid, "domain": di, "domain_name": dom,
                        "image_id": img,
                        "image_path": repo_relative(os.path.join(domain_dir(dom), img)),
                        "image_half": inventory[dom]["half"][img],
                        "noise_seed": noise_seed(phash, level, fam, dom, img),
                        "generator": f"fpcore.{gkey.rsplit('_v3L', 1)[0]}",
                        "generator_module_sha256": fpcore_sha,
                        **splits,
                        "disjoint_from_discrete_images": True,
                        "parameters_json": json.dumps(params, sort_keys=True),
                        "generator_condition_key": gkey,
                        "rgb_convention": "shared 2-D field" if shared else "per channel",
                    })
    expected = len(domains) * len(FAMILY_ORDER) * N_LEVELS * N_PHOTOS
    if len(rows) != expected:
        raise RuntimeError(f"manifest has {len(rows)} rows, expected {expected}")
    keys = {row_key(r) for r in rows}
    if len(keys) != len(rows):
        raise RuntimeError("row keys are not unique")
    seeds = {r["noise_seed"] for r in rows}
    if len(seeds) != len(rows):
        raise RuntimeError("noise seeds are not unique per cell")
    # Full crossing: every (family, level) must see every photograph of every domain.
    for fam in FAMILY_ORDER:
        for dom in domains:
            per_level = {}
            for r in rows:
                if r["family"] == fam and r["domain_name"] == dom:
                    per_level.setdefault(r["level"], set()).add(r["image_id"])
            sets = list(per_level.values())
            if len(sets) != N_LEVELS or any(s != sets[0] for s in sets) or len(sets[0]) != N_PHOTOS:
                raise RuntimeError(f"{fam}/{dom}: levels and photographs are not fully crossed")
    return rows


def row_key(row) -> str:
    return f"{row['condition_id']}|{row['domain_name']}|{row['image_id']}"


def manifest_hash(rows) -> str:
    return sha256_obj([{k: r[k] for k in MANIFEST_COLUMNS if k != "image_path"} for r in rows])


# ------------------------------------------------------------------ 5. reading it back
def load_manifest(out_dir: str):
    """The frozen manifest, as a list of dicts, with its hash re-verified against the file."""
    path = os.path.join(out_dir, "manifest.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"no frozen manifest at {path}; run noisefp.b2v3_design first")
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["level"] = int(r["level"])
        r["domain"] = int(r["domain"])
        r["noise_seed"] = int(r["noise_seed"])
        r["param_value"] = float(r["param_value"])
        r["protocol_version"] = int(r["protocol_version"])
        r["disjoint_from_discrete_images"] = str(r["disjoint_from_discrete_images"]) == "True"
    recorded = open(os.path.join(out_dir, "manifest_sha256.txt")).read().strip()
    got = manifest_hash(rows)
    if got != recorded:
        raise RuntimeError(f"manifest hash mismatch: file {got}, frozen {recorded}")
    return rows


#: What this process has already registered, so registering twice is a no-op rather than a refusal.
_REGISTERED: dict = {}


def register_conditions(rows):
    """Register the v3 generators in `fpcore.CONDITIONS` IN MEMORY ONLY, under the generator keys.

    No source file is modified and nothing pre-existing is overwritten. Idempotent within a process:
    a second call with the same manifest re-verifies the parameters and registers nothing.
    """
    _, F, _ = _legacy()
    seen = {}
    for r in rows:
        gkey = r["generator_condition_key"]
        q = row_params(r)
        if gkey in seen:
            if seen[gkey] != q:
                raise RuntimeError(f"{gkey}: two different parameter tuples share one generator key")
            continue
        if gkey in _REGISTERED:
            if _REGISTERED[gkey] != q:
                raise RuntimeError(f"{gkey}: already registered in this process with different "
                                   "parameters")
            seen[gkey] = q
            continue
        if gkey in F.CONDITIONS:
            raise RuntimeError(f"{gkey} already exists in fpcore.CONDITIONS; refusing to overwrite")
        fam = r["family"]
        F.CONDITIONS[gkey] = {
            "gaussian":    lambda q=q: F.n_gaussian(q["sigma"]),
            "laplacian":   lambda q=q: F.n_laplacian(q["sigma"]),
            "uniform":     lambda q=q: F.n_uniform(q["sigma"]),
            "poisson":     lambda q=q: F.n_poisson(q["peak"]),
            "speckle":     lambda q=q: F.n_speckle(q["sigma"]),
            "impulse":     lambda q=q: F.n_saltpepper(q["p"]),
            "correlated":  lambda q=q: F.n_corr_gauss(q["sigma"], q["length"]),
            "banding":     lambda q=q: F.n_banding(q["amp"], q["period"],
                                                   vertical=bool(round(q["orient"]))),
            "anisotropic": lambda q=q: F.n_aniso(q["sigma"], q["corr_x"], q["corr_y"]),
            "annular":     lambda q=q: F.n_annular(q["sigma"], q["f0"], bw=q["bw"]),
        }[fam]()
        seen[gkey] = q
        _REGISTERED[gkey] = q
    return sorted(seen)


def load_clean(domain: str, filenames, size: int = None):
    """Clean photographs by identity. Mirrors `run_all.load_domain` exactly: RGB, float64, centre crop."""
    from PIL import Image
    size = IMAGE_SIZE if size is None else size
    p = domain_dir(domain)
    out = []
    for f in filenames:
        a = np.asarray(Image.open(os.path.join(p, f)).convert("RGB"), dtype=np.float64)
        h, w = a.shape[:2]
        i0, j0 = (h - size) // 2, (w - size) // 2
        out.append(a[i0:i0 + size, j0:j0 + size])
    return np.stack(out)


def check_loader():
    """`load_clean` must reproduce `run_all.load_domain` bit for bit on the discrete identities."""
    RA, _, _ = _legacy()
    from noisefp import bench
    dom = bench.axes()[0][0]
    files = sorted(os.listdir(domain_dir(dom)))[:3]
    if not np.array_equal(RA.load_domain(dom, n=3), load_clean(dom, files)):
        raise RuntimeError("load_clean does not reproduce run_all.load_domain")
    return True


def noisy_of(row, clean=None):
    """The noisy cell of one manifest row, regenerated from its own parameters and seed."""
    _, _, rgbnoise = _legacy()
    if clean is None:
        clean = load_clean(row["domain_name"], [row["image_id"]])[0]
    rng = np.random.default_rng(int(row["noise_seed"]))
    return rgbnoise.apply_rgb(clean, row["generator_condition_key"], rng)


# ------------------------------------------------------------------ 6. entry point
def main(argv=None):
    ap = argparse.ArgumentParser(description="build and freeze the parametric suite v3 manifest")
    ap.add_argument("--out", default="outputs/b2v3")
    ap.add_argument("--freeze", action="store_true",
                    help="write the manifest; without it nothing is written")
    a = ap.parse_args(argv)

    from noisefp import bench
    os.makedirs(a.out, exist_ok=True)

    domains, _, _, _ = bench.axes()
    if len(domains) != 10:
        raise RuntimeError(f"{len(domains)} content domains, the design assumes 10")
    check_loader()
    levels = level_values()
    inventory, inv_table = photograph_inventory(domains)
    union = cross_check_identity_map()
    protocol = build_protocol(domains, levels, inventory)
    rows = build_manifest(domains, levels, inventory, protocol)
    mhash = manifest_hash(rows)

    print(f"protocol hash : {protocol['protocol_hash']}")
    print(f"manifest hash : {mhash}")
    print(f"manifest rows : {len(rows)}")
    print(f"union         : {len(protocol['union_candidates'])} candidates"
          + ("  (reproduces the frozen v2 identity map)" if union else ""))
    print("\nlevel table")
    for fam in FAMILY_ORDER:
        vals = "  ".join(f"{v:8.4f}" for v in levels[fam])
        print(f"  {fam:12s} {SHIFT_AXIS[fam]:8s} {vals}   held {NUISANCE[fam] or '-'}")
    print("\nphotograph inventory")
    for r in inv_table:
        print(f"  {r['domain']:16s} {r['total_files']:5d} files   fresh "
              f"{r['fresh_first']} .. {r['fresh_last']}   "
              f"{r['calibration_half']}/{r['test_half']} calibration/test")
    print("\nsplits")
    for s in SPLIT_ORDER:
        print(f"  {s}  calibration {SPLITS[s]['calibration']}  test {SPLITS[s]['test']}"
              f"   {SPLITS[s]['serves']}")

    manifest_path = os.path.join(a.out, "manifest.csv")
    hash_path = os.path.join(a.out, "manifest_sha256.txt")
    protocol_path = os.path.join(a.out, "protocol.json")
    cells = os.path.join(a.out, "cells")
    existing = [f for f in (os.listdir(cells) if os.path.isdir(cells) else []) if f.endswith(".pkl")]

    if os.path.exists(manifest_path):
        frozen_hash = open(hash_path).read().strip() if os.path.exists(hash_path) else None
        if frozen_hash != mhash:
            raise RuntimeError(
                "A frozen manifest already exists with a different hash. Refusing to alter a "
                "manifest that generation may already depend on.\n"
                f"  frozen     : {frozen_hash}\n  recomputed : {mhash}")
        print("\nfrozen manifest already present and identical; nothing written.")
        return 0
    if not a.freeze:
        print("\nPREVIEW ONLY: pass --freeze to write manifest.csv, manifest_sha256.txt "
              "and protocol.json.")
        return 0
    if existing:
        raise RuntimeError(f"{len(existing)} cell files already exist under {cells}; refusing to "
                           "write a new manifest over an in-progress run")
    with open(manifest_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    open(hash_path, "w").write(mhash + "\n")
    with open(protocol_path, "w") as fh:
        json.dump(protocol, fh, indent=2, sort_keys=True)
    print(f"\nmanifest FROZEN -> {manifest_path}")
    print(f"protocol        -> {protocol_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
