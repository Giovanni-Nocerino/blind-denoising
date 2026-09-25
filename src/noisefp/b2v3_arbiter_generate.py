"""Stage A - the query bank: residual descriptors of every candidate the design can ever need. GPU.

    python -m noisefp.b2v3_arbiter_generate --out outputs/b2v3

The anchored arm only ever compares two candidates per query, but WHICH two depends on the fold,
the split and the toolbox - and, because K is selected by a nested inner loop, on the inner fold as
well. `b2v3_arbiter.required_pairs` enumerates every (cell, candidate) pair any of those
configurations can ask for, so the nested selection never has to fall back on candidates produced
for a different fold. The count is printed before anything runs.

For each pair: regenerate the noisy cell from its own parameters and seed, run the candidate,
form `r = y - x̂`, and record `z(r, x̂)` and `leak(r, x̂)`. PSNR and NIQE are NOT recomputed - they
are already in `cells/` from the main run and are read from there by the analysis, so this stage
needs no metric network.

Resumable per (level, family, domain): a completed shard is validated against the manifest hash and
skipped, so resubmitting the identical script continues where it stopped.
"""
from __future__ import annotations
import argparse, os, time

import numpy as np

from noisefp import b2v3_design as D
from noisefp import b2v3_analysis as A
from noisefp import b2v3_arbiter as ARB
from noisefp import residual as R

t0 = time.time()


def log(m):
    print(f"[{time.time() - t0:7.1f}s] {m}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="residual descriptors for the arbiter study")
    ap.add_argument("--out", default="outputs/b2v3")
    ap.add_argument("--limit", type=int, default=0, help="stop after N cell groups (smoke run)")
    ap.add_argument("--no-nested", action="store_true",
                    help="enumerate outer folds only; the analysis could then not nest")
    a = ap.parse_args(argv)

    import torch
    from noisefp import b2v3_generate as G

    arb = os.path.join(a.out, "arbiter")
    os.makedirs(os.path.join(arb, "query_shards"), exist_ok=True)
    rows, P, Z13, meta, union = A.assemble(a.out)
    mhash = D.manifest_hash(rows)
    D.register_conditions(rows)
    toolbox_idx = D.toolbox_indices()
    domains = sorted(set(meta["domain"].tolist()))

    final = os.path.join(arb, "query_descriptors.npz")
    if os.path.exists(final):
        z = np.load(final, allow_pickle=True)
        if str(z["manifest_hash"]) == mhash:
            log(f"cache hit {final}; nothing to do")
            return 0
        log("existing query bank does not match this manifest; rebuilding")

    log("enumerating the pairs the nested design can require ...")
    need = ARB.required_pairs(P, Z13, meta, toolbox_idx, domains, nested=not a.no_nested,
                              progress=lambda k, n, m: log(f"  {k}/{n} configurations, {m} pairs"))
    per_row = {}
    for q, j in need:
        per_row.setdefault(q, set()).add(j)
    n_pairs = len(need)
    log(f"{n_pairs:,} (cell, candidate) pairs over {len(per_row):,} cells "
        f"= {n_pairs / (len(rows) * len(union)):.1%} of the main run "
        f"({np.mean([len(v) for v in per_row.values()]):.1f} candidates per cell)")
    log(f"projected: the main run did {len(rows) * len(union):,} inferences in 15.4 h, "
        f"so expect about {15.4 * n_pairs / (len(rows) * len(union)):.1f} h of inference "
        f"plus roughly {n_pairs * 0.2 / 3600:.1f} h of descriptors")

    groups = {}
    for q in per_row:
        r = rows[q]
        groups.setdefault((int(r["level"]), r["family"], r["domain_name"]), []).append(q)
    groups = dict(sorted(groups.items()))
    todo = [(k, v) for k, v in groups.items()
            if not os.path.exists(os.path.join(arb, "query_shards",
                                               f"L{k[0]}_{k[1]}_{k[2]}.npz"))]
    if a.limit:
        todo = todo[:a.limit]
    log(f"{len(groups) - len(todo)} shards already done, {len(todo)} to run")

    if todo:
        device = ("cuda" if torch.cuda.is_available() else
                  "mps" if torch.backends.mps.is_available() else "cpu")
        log(f"device {device}")
        t_load = time.perf_counter()
        fns = G.build_union_members(union, device)
        log(f"{len(fns)} candidates built in {time.perf_counter() - t_load:.1f} s")

        t1 = time.perf_counter()
        for n, ((lvl, fam, dom), qs) in enumerate(todo, 1):
            qs = sorted(qs)
            keys, cand, desc, leak = [], [], [], []
            for q in qs:
                row = rows[q]
                clean = D.load_clean(row["domain_name"], [row["image_id"]])[0]
                noisy = D.noisy_of(row, clean)
                for j in sorted(per_row[q]):
                    o = np.clip(np.asarray(fns[j](noisy), float), 0, 255)
                    if o.shape != clean.shape or not np.isfinite(o).all():
                        raise RuntimeError(f"candidate {union[j]} invalid on {D.row_key(row)}")
                    res = noisy - o
                    keys.append(D.row_key(row)); cand.append(j)
                    desc.append(R.field_descriptor(res, o))
                    leak.append(R.leakage(res, o))
            p = os.path.join(arb, "query_shards", f"L{lvl}_{fam}_{dom}.npz")
            np.savez_compressed(p + ".tmp.npz", keys=np.array(keys), candidate=np.array(cand),
                                desc=np.asarray(desc, float), leak=np.asarray(leak, float),
                                manifest_hash=np.array(mhash))
            os.replace(p + ".tmp.npz", p)
            el = time.perf_counter() - t1
            log(f"  [{n:4d}/{len(todo)}] L{lvl} {fam:<12s} {dom:<16s} {len(keys):4d} pairs "
                f"{el/60:7.1f} min  eta {el/n*(len(todo)-n)/60:7.1f} min")

    shards = sorted(os.listdir(os.path.join(arb, "query_shards")))
    if len(shards) != len(groups):
        log(f"{len(shards)}/{len(groups)} shards present; not assembling the final bank yet")
        return 0
    keys, cand, desc, leak = [], [], [], []
    for s in shards:
        z = np.load(os.path.join(arb, "query_shards", s), allow_pickle=True)
        if str(z["manifest_hash"]) != mhash:
            raise RuntimeError(f"shard {s} was built against a different manifest")
        keys.extend(z["keys"].tolist()); cand.extend(z["candidate"].tolist())
        desc.append(z["desc"]); leak.append(z["leak"])
    desc = np.concatenate(desc); leak = np.concatenate(leak)
    pairs = list(zip(keys, cand))
    if len(set(pairs)) != len(pairs):
        raise RuntimeError("duplicate (cell, candidate) pairs in the query bank")
    key_of = {D.row_key(r): i for i, r in enumerate(rows)}
    got = {(key_of[k], j) for k, j in pairs}
    missing = need - got
    if missing:
        raise RuntimeError(f"{len(missing)} required pairs are missing from the query bank")
    if not np.isfinite(desc).all() or not np.isfinite(leak).all():
        raise RuntimeError("non-finite values in the query bank")

    np.savez_compressed(final, keys=np.array(keys), candidate=np.array(cand, dtype=np.int32),
                        desc=desc, leak=leak, manifest_hash=np.array(mhash),
                        candidate_ids=np.array(union),
                        coordinate_names=np.array(R.Z13_NAMES))
    log(f"wrote {final}  {len(pairs):,} pairs, desc{desc.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
