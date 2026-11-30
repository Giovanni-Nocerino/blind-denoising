#!/usr/bin/env python3
"""The 22 statistics of V2/descriptor/stats_lib.py on the bank (18,000 cells) and the mixtures (13,500).

    python libstats.py [--nproc 10]

Writes results/lib_bank.npz and results/lib_mix.npz; build_contrasts.py turns them into the dscon
descriptor (results/bank_dscon.npz, results/desc_dscon.npz). Bank cells are regenerated from the b2v3
manifest; mixture cells from the frozen mixture manifest (fingerprint-checked).
"""
from __future__ import annotations
import argparse, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent; SUB = EXP.parent / "submission"
sys.path[:0] = [str(HERE), str(SUB / "lib"), str(SUB / "tools"), str(EXP / "descriptor")]
import mixture_design as MD                                          # noqa: E402

T0 = time.time()
def log(m): print(f"[{time.time() - T0:7.1f}s] {m}", flush=True)


def _clean(domain, image_id):
    """Central MD.SIZE crop of an ImageNette validation photograph (same as the bank generator)."""
    from PIL import Image
    dd = Path(os.environ["ZOO_ROOT"]) / "data" / "imagenette" / domain
    dd = dd / "val" if (dd / "val").is_dir() else dd
    im = np.asarray(Image.open(dd / image_id).convert("RGB"), dtype=np.float64)
    h, w = im.shape[:2]; i0, j0 = (h - MD.SIZE) // 2, (w - MD.SIZE) // 2
    return im[i0:i0 + MD.SIZE, j0:j0 + MD.SIZE]


def _tilt(y):
    import stats_lib as SL
    return np.array(list(SL.stats(y).values()))


def _bank_job(rows):
    D = MD._design(); D.register_conditions(rows)
    cache, out = {}, []
    for r in rows:
        k = (r["domain_name"], r["image_id"])
        if k not in cache:
            cache = {k: _clean(*k)}
        out.append(_tilt(D.noisy_of(r, clean=cache[k])))
    return out


def _mix_job(gnames):
    rows = MD.load_manifest(); G = MD.groups(rows)
    comps = MD.components(); idx, crops, _ = MD.load_crops()
    out = []
    for g in gnames:
        _, noisy = MD.generate_group(G[g], comps, idx, crops, verify=True)
        out.append((g, [_tilt(y) for y in noisy]))
    return out


def main(a):
    D = MD._design()
    cwd = os.getcwd(); os.chdir(SUB)
    import parametric as PR
    rows_p, _, Z13, _, _ = PR.assemble(); os.chdir(cwd)
    man = D.load_manifest(str(MD.NF / "rewrite" / "outputs" / "b2v3"))
    by = {D.row_key(r): r for r in man}
    bkeys = [f"{r['condition_id']}|{r['domain_name']}|{r['image_id']}" for r in rows_p]
    brows = [by[k] for k in bkeys]
    R = HERE / "results"; fb, fm = R / "lib_bank.npz", R / "lib_mix.npz"
    if not fb.exists():
        order = sorted(range(len(brows)), key=lambda i: (brows[i]["domain_name"], brows[i]["image_id"]))
        size = -(-len(order) // (a.nproc * 6))
        chunks = [order[i:i + size] for i in range(0, len(order), size)]
        import stats_lib as SL
        Tb = np.empty((len(brows), len(SL.NAMES))); done = 0
        with ProcessPoolExecutor(a.nproc) as ex:
            for ch, res in zip(chunks, ex.map(_bank_job, [[brows[i] for i in c] for c in chunks])):
                Tb[ch] = res; done += len(ch)
        log(f"bank {done}/{len(brows)}")
        np.savez(fb, keys=np.array(bkeys), T=Tb)
    Tb = np.load(fb)["T"]
    rows = MD.load_manifest(); G = list(MD.groups(rows)); keys = [r["row_key"] for r in rows]
    if not fm.exists():
        got = {}
        with ProcessPoolExecutor(a.nproc) as ex:
            for part in ex.map(_mix_job, [G[i::a.nproc * 3] for i in range(a.nproc * 3)]):
                for g, v in part:
                    got[g] = v
        log(f"mixtures {len(got)}/{len(G)} groups")
        np.savez(fm, row_keys=np.array(keys), T=np.array([v for g in G for v in got[g]]))
    Tm = np.load(fm)["T"]
    assert np.isfinite(Tb).all() and np.isfinite(Tm).all()
    log("done")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--nproc", type=int, default=10)
    main(ap.parse_args())
