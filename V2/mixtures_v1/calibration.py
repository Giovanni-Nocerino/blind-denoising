#!/usr/bin/env python3
"""Calibration references for the covered bank, on the bank's own photographs (31-60). POST-FREEZE.

    python calibration.py prepare [--nproc 10]     # local: cells, fingerprints, crops -> calibration/
    python calibration.py score --require-cuda [--domains 0-4]   # cluster GPU: 36 + FBCNN, PSNR only
    python calibration.py merge                    # local: results/calibration/cal_scores37.npz
    python calibration.py desc [--nproc 10]        # local: D13 and dscon of every cell

WHY. The covered-bank results so far used other domains' TEST cells (photographs 1-30) as mixture and
JPEG references: an estimate. Here the references are built once on the photographs of the parametric
bank (sorted positions 31-60 of each domain), never used by any test, and frozen before routing. The
test cells (photographs 1-30) stay pure queries.

CELLS (300 photographs each, 17,700 in all)
  mixcal     the 45 mixture pairs at L3, generator of mixture_design.mixture     label: the pair
  jpegcal    the 9 noise + JPEG conditions of the test suite (gaussian_15, gaussian_25, poisson_30 x
             quality 90/70/50), generator of fbcnn_all (rgbnoise.apply_rgb, then JPEG)
  jcleancal  JPEG alone at quality 90/70/50/30/10 (deterministic)
PART "jlow" (CAL_PART=jlow, 1 December 2026): JPEG alone at quality 20 and 5 on the same photographs,
the references for the paper's quality 20/10/5 study (quality 10 is already in the main part). Its own
inputs, protocol, scores and descriptors (suffix _jlow), so the frozen main part is not touched.
Seeds: sha256("journal-calibration-v1|<set>|<cond>|<domain>|<file>"), disjoint from every test seed.
Candidates: the 36 of Union-36 (score_mixtures.build_union, gate = score_mixtures.py gate) and FBCNN
(fbcnn_all.load_fbcnn, model gate on the stored JPEG-alone PSNR). PSNR only: no NR metrics, no SURE.
Every regenerated cell is checked against its local fingerprint before it is scored.
"""
from __future__ import annotations
import argparse, hashlib, json, os, re, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mixture_design as MD                                          # noqa: E402  (sets sys.path)
import fbcnn_all as FA                                               # noqa: E402

SEED_TAG = "journal-calibration-v1"
CAL = HERE / "calibration"
PART = os.environ.get("CAL_PART", "main")
SFX = "" if PART == "main" else f"_{PART}"
INPUTS = CAL / f"cal_inputs{SFX}.npz"
PROTO = CAL / f"cal_protocol{SFX}.json"
RES = Path(os.environ.get("CAL_RESULTS", HERE / "results" / "calibration")).expanduser()
GROUPS = RES / "groups"
PARTS = {
    "main": {
        "mixcal": [MD.pair_id(a, b) for a, b in MD.PAIRS],
        "jpegcal": [f"{b}+jpeg{q}" for b, q in FA.JPEG_CONDS],
        "jcleancal": [f"jpeg{q}" for q in FA.JCLEAN_Q],
    },
    "jlow": {"jcleancal": ["jpeg20", "jpeg5"]},
}
SETS = PARTS[PART]
NAMES37 = MD.UNION36 + ["FBCNN"]
T0 = time.time()
def log(m): print(f"[{time.time() - T0:7.1f}s] {m}", flush=True)


def seed(s, cond, d, f):
    return int(hashlib.sha256(f"{SEED_TAG}|{s}|{cond}|{d}|{f}".encode()).hexdigest()[:8], 16)


_COMPS = None
def cell(s, cond, d, f, x):
    """The noisy calibration cell (float64, 0..255) from its clean crop x."""
    global _COMPS
    if s == "mixcal":
        if _COMPS is None:
            _COMPS = MD.components()
        a, b = cond.split("+")
        return MD.mixture(x, _COMPS[a], _COMPS[b], seed(s, cond, d, f))
    if s == "jpegcal":
        b, q = cond.split("+jpeg")
        _, _, R = FA._legacy()
        y = R.apply_rgb(x, b, np.random.default_rng(seed(s, cond, d, f)))
        return FA.jpeg(y, int(q))
    if s == "jcleancal":
        return FA.jpeg(x, int(cond[4:]))
    raise ValueError(s)


def bank_photos():
    """{domain: sorted 30 image ids} of the parametric bank (b2v3 manifest), domains sorted."""
    D = MD._design()
    man = D.load_manifest(str(MD.NF / "rewrite" / "outputs" / "b2v3"))
    out = {}
    for r in man:
        out.setdefault(r["domain_name"], set()).add(r["image_id"])
    return {d: sorted(v) for d, v in sorted(out.items())}


def rows():
    """Every calibration cell in a fixed order: (set, cond, domain index, domain, file)."""
    z = np.load(INPUTS, allow_pickle=False)
    return [(str(s), str(c), int(di), str(d), str(f)) for s, c, di, d, f in
            zip(z["set"], z["cond"], z["dom_idx"], z["dom"], z["fname"])]


def groups(rs):
    out = {}
    for i, r in enumerate(rs):
        out.setdefault(f"{r[0]}|{r[1]}|{r[3]}", []).append(i)
    return out


def _fp_job(args):
    sub, crops = args
    return [FA.fp(cell(s, c, d, f, crops[f"{d}/{f}"].astype(np.float64))) for s, c, di, d, f in sub]


# ------------------------------------------------------------------ prepare (local)
def prepare(a):
    if INPUTS.exists() and not a.force:
        raise SystemExit(f"{INPUTS} exists: the calibration cells are frozen")
    photos = bank_photos()
    root = Path(os.environ["ZOO_ROOT"]) / "data" / "imagenette"
    if len(photos) != 10 or any(len(v) != 30 for v in photos.values()):
        raise SystemExit("bank photographs are not 10 x 30")
    for d, ids in photos.items():
        p = root / d / "val"; p = p if p.is_dir() else root / d
        if sorted(os.listdir(p))[30:60] != ids:
            raise SystemExit(f"{d}: the bank photographs are not sorted positions 31-60")
    test = {(r["domain_name"], r["image_id"]) for r in MD.load_manifest()}
    if any((d, f) in test for d, ids in photos.items() for f in ids):
        raise SystemExit("a calibration photograph is a test photograph")
    z = np.load(HERE / "fbcnn_inputs.npz", allow_pickle=False)
    allc = {str(k): c for k, c in zip(z["crop_keys"], z["crops"])}
    ck = [f"{d}/{f}" for d, ids in photos.items() for f in ids]
    crops = {k: allc[k] for k in ck}
    rs = [(s, c, di, d, f) for s, conds in SETS.items() for c in conds
          for di, (d, ids) in enumerate(photos.items()) for f in ids]
    G = {}
    for r in rs:
        G.setdefault(f"{r[0]}|{r[1]}|{r[3]}", []).append(r)
    fps = {}
    with ProcessPoolExecutor(a.nproc) as ex:
        for sub, out in zip(G.values(), ex.map(_fp_job, [(sub, crops) for sub in G.values()], chunksize=4)):
            for r, v in zip(sub, out):
                fps[r] = v
    seeds = [seed(s, c, d, f) for s, c, di, d, f in rs if s != "jcleancal"]
    if len(set(seeds)) != len(seeds):
        raise SystemExit("seeds are not unique")
    CAL.mkdir(exist_ok=True)
    np.savez_compressed(INPUTS, set=np.array([r[0] for r in rs]), cond=np.array([r[1] for r in rs]),
                        dom_idx=np.array([r[2] for r in rs]), dom=np.array([r[3] for r in rs]),
                        fname=np.array([r[4] for r in rs]), fp=np.array([fps[r] for r in rs]),
                        crop_keys=np.array(ck), crops=np.stack([crops[k] for k in ck]).astype(np.uint8))
    PROTO.write_text(json.dumps(dict(
        written=time.strftime("%Y-%m-%d %H:%M:%S"), seed_tag=SEED_TAG, part=PART, sets=SETS, n_cells=len(rs),
        photographs="parametric bank photographs, sorted positions 31-60 of <domain>/val",
        candidates=NAMES37, inputs_sha256=MD.sha256_file(INPUTS),
        mixture_protocol_sha256=MD.sha256_file(MD.PROTOCOL)), indent=1))
    log(f"wrote {INPUTS} ({INPUTS.stat().st_size / 1e6:.0f} MB): {len(rs)} cells, {len(G)} groups")


def _check_inputs():
    want = json.loads(PROTO.read_text())["inputs_sha256"]
    if MD.sha256_file(INPUTS) != want:
        raise SystemExit("cal_inputs.npz differs from cal_protocol.json")


def regenerate(idx, rs, crops, fp, verify=True):
    X, Y = [], []
    for i in idx:
        s, c, di, d, f = rs[i]
        x = crops[f"{d}/{f}"].astype(np.float64); y = cell(s, c, d, f, x)
        if verify:
            a, b = FA.fp(y); a0, b0 = fp[i]
            if abs(a - a0) > 1e-9 * abs(a0) or abs(b - b0) > 1e-9 * abs(b0):
                raise SystemExit(f"input gate failed at {rs[i]}: regenerated cell differs from its fingerprint")
        X.append(x); Y.append(y)
    return np.stack(X), np.stack(Y)


def group_file(g):
    return GROUPS / (re.sub(r"[^A-Za-z0-9_.+-]", "_", g) + ".npz")


# ------------------------------------------------------------------ score (cluster GPU)
def fbcnn_gate(model, dev, batch):
    z = np.load(FA.INPUTS, allow_pickle=True)
    crops = {str(k): c for k, c in zip(z["crop_keys"], z["crops"])}
    exp = {str(k): tuple(v) for k, v in zip(z["jclean0_keys"], z["jclean0_fp"])}
    ref = np.load(HERE / "m_jpeg_fbcnn_scores.npz", allow_pickle=True)
    keys, P = FA._score_stream(model, dev, FA.cells("jclean0", crops), batch, exp)
    doms, photos = FA.test_photos(); qs = [str(x) for x in ref["jpeg_conditions"]]
    want = np.array([ref["P_jpeg"][0, qs.index(k.split("|")[0]), photos[doms[0]].index(k.split("|")[2])] for k in keys])
    gap = float(np.abs(P - want).max()); log(f"FBCNN model gate: max |dPSNR| {gap:.4f} dB on {len(P)} cells")
    if gap > 0.01:
        raise SystemExit("FBCNN model gate failed")


def score(a):
    import torch
    import score_mixtures as SM
    from train_specialists import device, psnr_np
    _check_inputs()
    dev = device(a.require_cuda)
    rs = rows(); z = np.load(INPUTS, allow_pickle=False)
    crops = {str(k): c for k, c in zip(z["crop_keys"], z["crops"])}; fp = z["fp"]
    keep = SM.parse_domains(a.domains)
    G = [(g, idx) for g, idx in groups(rs).items() if keep is None or rs[idx[0]][2] in keep]
    want = a.candidates.split(",") if a.candidates else None
    names, fns = SM.build_union(dev, want, a.threads)
    if not a.no_fbcnn:
        model = FA.load_fbcnn(dev); fbcnn_gate(model, dev, a.batch)
        names = names + ["FBCNN"]; fns = fns + [lambda x: FA.denoise(model, x, dev, a.batch)]
    GROUPS.mkdir(parents=True, exist_ok=True)
    todo = []
    for g, idx in G:
        p = group_file(g)
        if p.exists():
            q = np.load(p, allow_pickle=False)
            if [str(n) for n in q["names"]] == names and q["idx"].tolist() == idx and np.isfinite(q["P"]).all():
                continue
            raise SystemExit(f"{p} exists but does not match; move it away deliberately")
        todo.append((g, idx))
    log(f"{len(G) - len(todo)} of {len(G)} groups done; {len(todo)} to run on {dev}, {len(names)} candidates")
    if a.limit:
        todo = todo[:a.limit]
    t_all = time.time()
    for n, (g, idx) in enumerate(todo, 1):
        t0 = time.time()
        X, Y = regenerate(idx, rs, crops, fp)
        P = np.empty((len(idx), len(names)))
        for k, (nm, f) in enumerate(zip(names, fns)):
            den = f(Y)
            if den.shape != Y.shape or not np.isfinite(den).all():
                raise SystemExit(f"{nm} produced an invalid output on {g}")
            P[:, k] = [psnr_np(c, o) for c, o in zip(X, den)]
        tmp = group_file(g).with_suffix(".tmp.npz")
        np.savez(tmp, idx=np.array(idx), names=np.array(names), P=P, device=str(dev), torch=torch.__version__)
        os.replace(tmp, group_file(g))
        el = time.time() - t_all
        log(f"{n}/{len(todo)} {g}: {time.time() - t0:.0f}s, oracle {P.max(1).mean():.2f}, "
            f"best {names[int(P.mean(0).argmax())]}; eta {el / n * (len(todo) - n) / 3600:.1f} h")


# ------------------------------------------------------------------ merge, descriptors (local)
def merge(a):
    rs = rows(); G = groups(rs)
    have = [g for g in G if group_file(g).exists()]
    log(f"{len(have)} of {len(G)} groups on disk")
    if len(have) < len(G):
        return
    P = np.full((len(rs), len(NAMES37)), np.nan)
    for g, idx in G.items():
        q = np.load(group_file(g), allow_pickle=False)
        assert [str(n) for n in q["names"]] == NAMES37 and q["idx"].tolist() == idx
        P[idx] = q["P"]
    assert np.isfinite(P).all()
    np.savez_compressed(RES / f"cal_scores37{SFX}.npz", P=P, names=np.array(NAMES37),
                        inputs_sha256=json.loads(PROTO.read_text())["inputs_sha256"])
    log(f"wrote cal_scores37{SFX}.npz {P.shape}; mean oracle {P.max(1).mean():.2f}")


def _desc_job(args):
    idx, rs, crops, fp = args
    import ood_eval as OE
    _, Y = regenerate(idx, rs, crops, fp)
    return [OE._desc(y)[1:] for y in Y]


def desc(a):
    _check_inputs()
    rs = rows(); z = np.load(INPUTS, allow_pickle=False)
    crops = {str(k): c for k, c in zip(z["crop_keys"], z["crops"])}; fp = z["fp"]
    G = list(groups(rs).values())
    Z13 = np.empty((len(rs), 13)); DS = np.empty((len(rs), 7))
    with ProcessPoolExecutor(a.nproc) as ex:
        for n, (idx, out) in enumerate(zip(G, ex.map(_desc_job, [(i, rs, crops, fp) for i in G], chunksize=2)), 1):
            for i, (z13, ds) in zip(idx, out):
                Z13[i] = z13; DS[i] = ds
            if n % 50 == 0:
                log(f"descriptors: {n}/{len(G)} groups")
    assert np.isfinite(Z13).all() and np.isfinite(DS).all()
    np.savez(CAL / f"cal_desc{SFX}.npz", Z13=Z13, DS=DS, inputs_sha256=json.loads(PROTO.read_text())["inputs_sha256"])
    log(f"wrote calibration/cal_desc{SFX}.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "score", "merge", "desc"])
    ap.add_argument("--nproc", type=int, default=10)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--require-cuda", action="store_true")
    ap.add_argument("--domains", default="")
    ap.add_argument("--candidates", default="", help="smoke tests only, with --limit and CAL_RESULTS")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-fbcnn", action="store_true", help="smoke tests only")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    a = ap.parse_args()
    if a.stage == "score" and (a.candidates or a.no_fbcnn) and (not a.limit or "CAL_RESULTS" not in os.environ):
        raise SystemExit("--candidates is for smoke tests: give --limit and set CAL_RESULTS to a scratch dir")
    {"prepare": prepare, "score": score, "merge": merge, "desc": desc}[a.stage](a)


if __name__ == "__main__":
    main()
