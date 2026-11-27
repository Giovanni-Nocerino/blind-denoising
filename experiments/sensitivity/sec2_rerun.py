"""Experiment 2.1 (and 2.2-2.5) re-run, raw descriptor and deployment representation.

    python sec2_rerun.py raw        # z13 exactly as sec2.py has always called it
    python sec2_rerun.py deploy     # the vector the router actually sees

Follows the 18 September handout. Nothing in `rewrite/` is written to and nothing in
`rewrite/outputs/sec2/` is touched: each variant writes its own directory beside this file.

The only difference between the two variants is the descriptor:

    raw       z13(y)
    deploy    z13(y) with marg_var -> log(marg_var) and marg_kurt -> asinh(marg_kurt)

which are the two deterministic, monotone corrections `z17.py` applies before the per-fold z-score,
and therefore the representation every routing number in the paper is computed from. Images,
generators, parameter ranges, seeds and aggregation are identical across the two runs, so the two
sensitivity matrices are on the same scale and can be differenced cell by cell.

Both runs also export `image_manifest.csv` (the 40 photographs actually used, with SHA-256) and
`provenance.json` (descriptor source hash, coordinate order, transform, git commit), which the
historical run did not record.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NF = os.environ.get("NF_ROOT") or os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(NF, "rewrite", "src"))

IMAGES_DIR = os.environ.get("SEC2_IMAGE_DIR") or os.path.join(
    NF, "zerotrain_zoo", "data", "imagenette")
CONFIG = dict(n_images=40, n_seeds=5, n_sweep=13, size=256, seed=20260906)


def sha256(path, blocks=None):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest(out_dir, n, size, image_dir):
    """The photographs `load_images` will accept, in its own order — recorded, as it never was."""
    from PIL import Image
    from noisefp.sec2 import collect_images

    groups = collect_images(image_dir)
    keys, limit, paths, i = sorted(groups), 3 * n + 20, [], 0
    while len(paths) < limit and any(len(groups[k]) > i for k in keys):
        for k in keys:
            if len(groups[k]) > i and len(paths) < limit:
                paths.append(groups[k][i])
        i += 1
    rows, used = [], 0
    for f in paths:
        if used >= n:
            break
        try:
            with Image.open(f) as im:
                a = np.asarray(im.convert("RGB"), dtype=np.float64)
        except Exception as exc:                                  # noqa: BLE001
            rows.append((f, "skipped:" + type(exc).__name__, ""))
            continue
        if a.shape[0] < size or a.shape[1] < size:
            rows.append((f, "skipped:too_small", ""))
            continue
        rows.append((f, "used", sha256(f)))
        used += 1
    with open(os.path.join(out_dir, "image_manifest.csv"), "w") as fh:
        fh.write("path,status,sha256\n")
        for path, status, digest in rows:
            fh.write(f"{path},{status},{digest}\n")
    return used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variant", choices=("raw", "deploy"))
    ap.add_argument("--images-dir", default=IMAGES_DIR)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or os.path.join(HERE, f"out_{args.variant}")
    os.makedirs(out, exist_ok=True)

    # `sec2.main` does `from noisefp.z13 import z13, NAMES, BLOCKS` INSIDE the function, so the
    # names are rebound at call time: patching `sec2.z13` is a silent no-op that produces a
    # complete, plausible, wrong result. The substitution has to happen in the source module.
    import noisefp.z13 as z13mod
    from noisefp import sec2

    raw_z13, RAW_NAMES = z13mod.z13, list(z13mod.NAMES)
    if RAW_NAMES[:3] != ["marg_var", "marg_skew", "marg_kurt"]:
        raise SystemExit(f"unexpected coordinate order: {RAW_NAMES}")

    names = list(RAW_NAMES)
    if args.variant == "deploy":
        def z13_deploy(y):
            v = np.asarray(raw_z13(y), float).copy()
            v[0] = np.log(max(float(v[0]), 1e-6))     # marg_var  -> log
            v[2] = np.arcsinh(float(v[2]))            # marg_kurt -> asinh
            return v
        # The coordinate NAMES stay as they are: experiments 2.3-2.5 look coordinates up by name
        # (`NAMES.index("marg_var")`), so renaming them crashes the run. The transform is recorded
        # in provenance.json and in coordinate_labels.json instead.
        z13mod.z13 = z13_deploy
        sec2.z13 = z13_deploy
        probe = np.clip(np.random.default_rng(0).normal(128, 20, (64, 64)), 0, 255)
        import importlib
        if importlib.import_module("noisefp.z13").z13 is not z13_deploy:
            raise SystemExit("the descriptor substitution did not take")
        if abs(float(raw_z13(probe)[0]) - float(z13_deploy(probe)[0])) < 1e-9:
            raise SystemExit("the transform is a no-op on the probe: check the coordinate order")

    used = manifest(out, CONFIG["n_images"], CONFIG["size"], args.images_dir)
    try:
        commit = subprocess.run(["git", "-C", NF, "rev-parse", "HEAD"],
                                capture_output=True, text=True).stdout.strip() or "unknown"
    except Exception:                                             # noqa: BLE001
        commit = "unknown"
    json.dump({
        "variant": args.variant,
        "transform": "none" if args.variant == "raw"
                     else "marg_var -> log(marg_var); marg_kurt -> asinh(marg_kurt)",
        "coordinate_order": names,
        "descriptor_source_sha256": sha256(os.path.join(NF, "rewrite/src/noisefp/z13.py")),
        "sec2_source_sha256": sha256(os.path.join(NF, "rewrite/src/noisefp/sec2.py")),
        "images_dir": args.images_dir, "images_used": used, "git_commit": commit,
        **CONFIG,
    }, open(os.path.join(out, "provenance.json"), "w"), indent=2)

    sec2.main(["--images-dir", args.images_dir, "--out", out,
               "--n-images", str(CONFIG["n_images"]), "--n-seeds", str(CONFIG["n_seeds"]),
               "--n-sweep", str(CONFIG["n_sweep"]), "--size", str(CONFIG["size"]),
               "--seed", str(CONFIG["seed"])])

    if args.variant == "deploy":
        json.dump({"marg_var": "log(marg_var)", "marg_kurt": "asinh(marg_kurt)"},
                  open(os.path.join(out, "coordinate_labels.json"), "w"), indent=2)
        # post-condition: the transformed rows must actually differ from the raw run's
        raw_csv = os.path.join(HERE, "out_raw", "sensitivity.csv")
        if os.path.exists(raw_csv):
            import csv as _csv
            raw_rows = {r[0]: r[1:] for r in _csv.reader(open(raw_csv))}
            new_rows = {r[0]: r[1:] for r in _csv.reader(open(os.path.join(out, "sensitivity.csv")))}
            same = [k for k in ("marg_var", "marg_kurt")
                    if raw_rows.get(k) == new_rows.get(k)]
            if same:
                raise SystemExit(f"{same} identical to the raw run: the substitution did not take")
            print(f"[ok] deploy: marg_var and marg_kurt differ from the raw run, as they must")


if __name__ == "__main__":
    main()
