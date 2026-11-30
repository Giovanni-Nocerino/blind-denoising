#!/usr/bin/env python3
"""Descriptors of the 13,500 mixture cells (CPU, local). POST-FREEZE (journal version).

    python descriptors.py [--descriptor d13] [--nproc 10]

Regenerates every cell from the frozen manifest (fingerprint-checked), computes the descriptor and
writes results/desc_<name>.npz (row_keys in manifest order, Z). Before that it recomputes the
descriptor on four cells of the parametric bank and requires the frozen bank values: the mixture
descriptors and the bank descriptors must come from the same code.

The descriptor is a plug-in (DESCRIPTORS below): when the redesigned statistics arrive, add an
entry that maps an RGB float64 image in [0, 255] to a vector and give the matching bank tensor.
"""
from __future__ import annotations
import argparse, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SUB = HERE.parent.parent / "submission"
sys.path[:0] = [str(HERE), str(SUB / "lib"), str(SUB / "tools")]
import mixture_design as MD                                         # noqa: E402

T0 = time.time()
def log(m): print(f"[{time.time() - T0:7.1f}s] {m}", flush=True)


def _d13(img):
    import d13_final as Dz
    return Dz.z13(img)


DESCRIPTORS = {"d13": _d13}


def _job(args):
    name, gnames = args
    rows = MD.load_manifest(); G = MD.groups(rows)
    comps = MD.components(); idx, crops, _ = MD.load_crops()
    f = DESCRIPTORS[name]
    out = []
    for g in gnames:
        sub = G[g]
        _, noisy = MD.generate_group(sub, comps, idx, crops, verify=True)
        out.append((g, [r["row_key"] for r in sub], np.stack([f(y) for y in noisy])))
    return out


def gate(name):
    """The descriptor on regenerated bank cells must equal the frozen bank tensor."""
    D = MD._design()                 # the rewrite's noisefp, before submission/src can shadow it
    os.chdir(SUB)
    import parametric as PR
    rows_p, _, Z13, _, _ = PR.assemble()
    log(f"noisefp from {D.__file__}")
    man = D.load_manifest(str(MD.NF / "rewrite" / "outputs" / "b2v3"))
    D.register_conditions(man)
    idx = {f"{r['condition_id']}|{r['domain_name']}|{r['image_id']}": i for i, r in enumerate(rows_p)}
    for k in (0, 4321, 9876, 17999):
        r = man[k]; i = idx[D.row_key(r)]
        # clean crop as load_clean makes it, read from the zoo's photographs by absolute path
        from PIL import Image
        dd = Path(os.environ["ZOO_ROOT"]) / "data" / "imagenette" / r["domain_name"]
        dd = dd / "val" if (dd / "val").is_dir() else dd
        im = np.asarray(Image.open(dd / r["image_id"]).convert("RGB"), dtype=np.float64)
        h, w = im.shape[:2]; i0, j0 = (h - MD.SIZE) // 2, (w - MD.SIZE) // 2
        clean = im[i0:i0 + MD.SIZE, j0:j0 + MD.SIZE]
        dz = float(np.abs(DESCRIPTORS[name](D.noisy_of(r, clean=clean)) - Z13[i]).max())
        log(f"gate {D.row_key(r)}: max |dZ| {dz:.2e}")
        if dz > 1e-8:
            raise SystemExit("descriptor gate failed: bank and mixture descriptors would differ")
    os.chdir(HERE)


def main(a):
    gate(a.descriptor)
    rows = MD.load_manifest(); G = list(MD.groups(rows))
    chunks = [(a.descriptor, G[i::a.nproc * 3]) for i in range(a.nproc * 3)]
    got = {}
    with ProcessPoolExecutor(a.nproc) as ex:
        for part in ex.map(_job, chunks):
            for g, keys, Z in part:
                got[g] = (keys, Z)
            log(f"{len(got)}/{len(G)} groups")
    keys = [k for g in G for k in got[g][0]]
    Z = np.concatenate([got[g][1] for g in G])
    assert keys == [r["row_key"] for r in rows] and np.isfinite(Z).all()
    out = HERE / "results" / f"desc_{a.descriptor}.npz"
    np.savez_compressed(out, row_keys=np.array(keys), Z=Z,
                        manifest_sha256=MD.MANIFEST_SHA.read_text().strip())
    log(f"wrote {out}: {Z.shape}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--descriptor", default="d13", choices=sorted(DESCRIPTORS))
    ap.add_argument("--nproc", type=int, default=10)
    main(ap.parse_args())
