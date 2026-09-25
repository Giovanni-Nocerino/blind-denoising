"""Parametric suite v3 - the GPU stage: 23 candidates on every one of the 18,000 cells.

    python -m noisefp.b2v3_generate --out outputs/b2v3

    18,000 cells x 23 candidates = 414,000 denoiser inferences.

The work is grouped by (level, family, domain) - 600 atomic groups of thirty photographs - and each
group is written to its own pickle. A group that already exists on disk is VALIDATED on reload and
skipped, so resubmitting the identical script after a wall-clock kill continues where it stopped.
That resume path is not a convenience: a queue that allows one running job does not forgive a
wasted 23 hours.

The candidate construction and the inference loop are ported from the v2 confirmatory notebook
(cells 22 and 23) rather than re-derived. One model instance is shared across its sigma variants,
which is what keeps the eleven checkpoints inside one GPU.

NIQE is recorded here because it is nearly free alongside the PSNR and the later ablation will want
it. It must not enter any primary number: the primary policy is Z13 `hard`, and only that.
"""
from __future__ import annotations
import argparse, os, pickle, time

import numpy as np

from noisefp import b2v3_design as D


def cell_path(out_dir: str, level: int, family: str, domain: str) -> str:
    return os.path.join(out_dir, "cells", f"L{level}_{family}_{domain}.pkl")


def group_rows(rows):
    """{(level, family, domain): [rows...]} in a deterministic order."""
    groups = {}
    for r in rows:
        groups.setdefault((int(r["level"]), r["family"], r["domain_name"]), []).append(r)
    for k in groups:
        groups[k].sort(key=lambda r: r["image_id"])
    return dict(sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])))


def validate_cell(z, sub, union, protocol_hash, manifest_hash):
    """Every axis of a cached cell is checked against the manifest before it is trusted."""
    checks = {
        "protocol_hash": z.get("protocol_hash") == protocol_hash,
        "manifest_hash": z.get("manifest_hash") == manifest_hash,
        "candidate_order": list(z.get("candidate_ids", [])) == list(union),
        "condition_id": z.get("condition_id") == sub[0]["condition_id"],
        "parameters": z.get("parameters_json") == sub[0]["parameters_json"],
        "generator_key": z.get("generator_condition_key") == sub[0]["generator_condition_key"],
        "image_ids": list(z.get("image_ids", [])) == [r["image_id"] for r in sub],
        "image_halves": list(z.get("image_halves", [])) == [r["image_half"] for r in sub],
        "noise_seeds": [int(s) for s in z.get("noise_seeds", [])] == [int(r["noise_seed"])
                                                                     for r in sub],
        "shapes": (np.asarray(z.get("psnr")).shape == (len(sub), len(union))
                   if z.get("psnr") is not None else False),
        "finite": bool(np.isfinite(np.asarray(z.get("psnr", np.array([np.nan])))).all()
                       and np.isfinite(np.asarray(z.get("niqe", np.array([np.nan])))).all()),
    }
    return all(checks.values()), checks


def build_union_members(union, device):
    """The 23 union candidates, constructed exactly as the v2 confirmatory run constructed them.

    Classical operators come from `fpcore.build_zoo(fast=True)`, wrapped per channel. Learned ones
    come from `deepinv.models` plus `nafnet_official` and `complementary_toolbox`. Checkpoints are
    instantiated once and shared across their sigma variants, which is what fits them in memory.
    """
    import torch  # noqa: F401  (imported for its side effects on the model constructors)
    RA, F, _ = D._legacy()
    import complementary_toolbox as CT
    import deepinv.models as Mo
    import nafnet_official as NO
    from paths import COMPLEMENTARY_CACHE_DIR

    fns = {}
    for name, fn in F.build_zoo(fast=True).items():
        fns[name] = (lambda y, f=fn: np.stack([f(y[..., c]) for c in range(3)], -1))

    weights = None
    if os.path.isdir(COMPLEMENTARY_CACHE_DIR) and os.listdir(COMPLEMENTARY_CACHE_DIR):
        weights = COMPLEMENTARY_CACHE_DIR / sorted(os.listdir(COMPLEMENTARY_CACHE_DIR))[-1]

    SPEC = {"S_DRUNet_s15": (lambda: Mo.DRUNet(pretrained="download"), 15),
            "S_DRUNet_s25": (lambda: Mo.DRUNet(pretrained="download"), 25),
            "S_DRUNet_s50": (lambda: Mo.DRUNet(pretrained="download"), 50),
            "S_SCUNet_real": (lambda: Mo.SCUNet(pretrained="download"), None),
            "S_SwinIR_s15": (lambda: Mo.SwinIR(pretrained="download"), None),
            "S_PromptIR": (lambda: Mo.PromptIR(pretrained="download"), None),
            "S_Restormer_gau": (lambda: Mo.Restormer(pretrained="denoising"), None),
            "S_Restormer_real": (lambda: Mo.Restormer(pretrained="denoising_real"), None)}
    shared = {}
    for name in [c for c in union if c in SPEC]:
        ctor, sig = SPEC[name]
        key = name.rsplit("_s", 1)[0] if sig is not None else name
        if key not in shared:
            shared[key] = ctor().to(device).eval()
        fns[name] = (lambda y, m=shared[key], s=sig: RA.apply_neural(m, s, 255., y, device))
    for lvl, nm in ((25, "S_SwinIR_s25"), (50, "S_SwinIR_s50")):
        if nm in union:
            m, _ = CT._build_swinir(lvl, device, weights)
            fns[nm] = (lambda y, m=m: RA.apply_neural(m, None, 255., y, device))
    if "S_NAFNet_SIDD_w32" in union:
        naf = NO.load_sidd_width32(
            NO.download_official_checkpoint(weights / "weights" / NO.SIDD_WIDTH32_FILENAME), device)
        fns["S_NAFNet_SIDD_w32"] = (lambda y: RA.apply_neural(naf, None, 255., y, device))
    if "adaptive_median_w7" in union:
        fns["adaptive_median_w7"] = (
            lambda y: CT.adaptive_median_rgb(y, CT.ComplementaryConfig().adaptive_max_window))

    missing = [c for c in union if c not in fns]
    if missing:
        raise RuntimeError("union candidates could not be built: " + ", ".join(missing))
    return [fns[c] for c in union]


def main(argv=None):
    ap = argparse.ArgumentParser(description="run the 23 union candidates over the v3 grid")
    ap.add_argument("--out", default="outputs/b2v3")
    ap.add_argument("--nr-metric", default="niqe")
    ap.add_argument("--limit", type=int, default=0,
                    help="stop after this many groups; a smoke run, not a partial result")
    ap.add_argument("--no-qualitative", action="store_true",
                    help="skip the one saved sample per condition")
    a = ap.parse_args(argv)

    import torch, pyiqa
    RA, _, _ = D._legacy()

    rows = D.load_manifest(a.out)
    protocol_hash = rows[0]["protocol_hash"]
    mhash = D.manifest_hash(rows)
    D.register_conditions(rows)
    union, _ = D.union_candidates()
    os.makedirs(os.path.join(a.out, "cells"), exist_ok=True)

    groups = group_rows(rows)
    todo = []
    for key, sub in groups.items():
        p = cell_path(a.out, *key)
        if os.path.exists(p):
            with open(p, "rb") as fh:
                ok, checks = validate_cell(pickle.load(fh), sub, union, protocol_hash, mhash)
            if ok:
                continue
            failed = [k for k, v in checks.items() if not v]
            raise RuntimeError(f"stale or inconsistent cell {p} (failed: {failed}); delete it "
                               "deliberately before resuming")
        todo.append((key, sub))
    n_valid = len(groups) - len(todo)
    if a.limit:
        todo = todo[:a.limit]

    device = ("cuda" if torch.cuda.is_available() else
              "mps" if torch.backends.mps.is_available() else "cpu")
    nr_device = device if device != "mps" else "cpu"
    qualitative_domain = rows[0]["domain_name"]
    print(f"{n_valid} of {len(groups)} groups already valid; {len(todo)} to run; "
          f"device={device}", flush=True)
    if not todo:
        print("nothing to do.")
        return 0

    t_load = time.perf_counter()
    fns = build_union_members(union, device)
    model_load_s = time.perf_counter() - t_load
    metric = pyiqa.create_metric(a.nr_metric, device=nr_device)
    if not metric.lower_better:
        raise RuntimeError("the protocol assumes lower-is-better for " + a.nr_metric)
    print(f"{len(fns)} candidates built in {model_load_s:.1f} s", flush=True)

    def score(stack):
        t = torch.from_numpy(np.ascontiguousarray(stack / 255.)).permute(0, 3, 1, 2)
        with torch.no_grad():
            return metric(t.float().to(nr_device)).detach().cpu().numpy().reshape(-1).astype(float)

    K = len(union)
    t0 = time.perf_counter()
    for n, ((level, family, domain), sub) in enumerate(todo, 1):
        cleans = D.load_clean(domain, [r["image_id"] for r in sub])
        ni = len(sub)
        P = np.full((ni, K), np.nan)
        S = np.full((ni, K), np.nan)
        t_inf = np.zeros((ni, K))
        t_nr = np.zeros(ni)
        for r_i, (row, clean) in enumerate(zip(sub, cleans)):
            noisy = D.noisy_of(row, clean)
            outs = np.empty((K,) + clean.shape)
            for j, fn in enumerate(fns):
                ts = time.perf_counter()
                o = np.clip(np.asarray(fn(noisy), float), 0, 255)
                t_inf[r_i, j] = time.perf_counter() - ts
                if o.shape != clean.shape or not np.isfinite(o).all():
                    raise RuntimeError(f"candidate {union[j]} produced an invalid output on "
                                       f"{domain}/{row['image_id']} ({row['condition_id']})")
                outs[j] = o
                P[r_i, j] = RA.psnr(clean, o)
            ts = time.perf_counter()
            S[r_i] = score(outs)
            t_nr[r_i] = time.perf_counter() - ts
            if not np.isfinite(S[r_i]).all():
                raise RuntimeError("non-finite no-reference score; refusing to silently drop a row")
            # One saved sample per condition, from the first content domain only: 60 files, not
            # 18,000. It is a qualitative figure source and enters no number.
            if (not a.no_qualitative) and r_i == 0 and domain == qualitative_domain:
                qd = os.path.join(a.out, "qualitative", f"L{level}_{family}")
                os.makedirs(qd, exist_ok=True)
                np.savez_compressed(os.path.join(qd, "sample.npz"),
                                    clean=clean.astype(np.uint8),
                                    noisy=noisy.astype(np.uint8),
                                    outputs=outs.astype(np.uint8),
                                    candidate_ids=np.array(union),
                                    row_key=np.array(D.row_key(row)))
        payload = {"protocol_hash": protocol_hash, "manifest_hash": mhash,
                   "level": int(level), "family": family, "domain": domain,
                   "condition_id": sub[0]["condition_id"],
                   "parameters_json": sub[0]["parameters_json"],
                   "generator_condition_key": sub[0]["generator_condition_key"],
                   "candidate_ids": list(union),
                   "image_ids": [r["image_id"] for r in sub],
                   "image_halves": [r["image_half"] for r in sub],
                   "noise_seeds": [int(r["noise_seed"]) for r in sub],
                   "row_keys": [D.row_key(r) for r in sub],
                   "psnr": P, "niqe": S, "nr_metric": a.nr_metric,
                   "inference_time_s": t_inf, "niqe_time_s": t_nr,
                   "device": device, "nr_device": nr_device,
                   "model_load_s": model_load_s, "written_at": time.time()}
        dest = cell_path(a.out, level, family, domain)
        tmp = dest + ".tmp"
        with open(tmp, "wb") as fh:
            pickle.dump(payload, fh)
        with open(tmp, "rb") as fh:
            ok, checks = validate_cell(pickle.load(fh), sub, union, protocol_hash, mhash)
        if not ok:
            os.remove(tmp)
            raise RuntimeError(f"cell validation failed before rename: "
                               f"{[k for k, v in checks.items() if not v]}")
        os.replace(tmp, dest)
        el = time.perf_counter() - t0
        print(f"  [{n:4d}/{len(todo)}] L{level} {family:<12s} {domain:<16s} "
              f"{el / 60:7.1f} min elapsed   eta {el / n * (len(todo) - n) / 60:7.1f} min",
              flush=True)
    print(f"done: {len(todo)} groups in {(time.perf_counter() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
