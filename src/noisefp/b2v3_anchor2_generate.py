"""Stage A2 - the delta query bank: only the residual descriptors protocol v2 adds. GPU.

    python -m noisefp.b2v3_anchor2_generate --out outputs/b2v3

v1's bank already holds every (cell, candidate) pair the `fixed` anchor needs. This stage enumerates
what v2 needs, SUBTRACTS what v1 already produced, and generates only the difference - about 40% of
v1's work rather than 140%. The v1 bank is never rewritten; the analysis loads both and merges them.

Resumable per (level, family, domain), like v1.
"""
from __future__ import annotations
import argparse, os, time

import numpy as np

from noisefp import b2v3_design as D
from noisefp import b2v3_analysis as A
from noisefp import b2v3_anchor2 as A2
from noisefp import residual as R

t0 = time.time()


def log(m):
    print(f"[{time.time() - t0:7.1f}s] {m}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="delta residual descriptors for anchor protocol v2")
    ap.add_argument("--out", default="outputs/b2v3")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)

    import torch
    from noisefp import b2v3_generate as G

    arb = os.path.join(a.out, "arbiter")
    os.makedirs(os.path.join(arb, "query_shards_v2"), exist_ok=True)
    rows, P, Z13, meta, union = A.assemble(a.out)
    mhash = D.manifest_hash(rows)
    D.register_conditions(rows)
    toolbox_idx = D.toolbox_indices()
    domains = sorted(set(meta["domain"].tolist()))
    key_of = {D.row_key(r): i for i, r in enumerate(rows)}

    final = os.path.join(arb, "query_descriptors_v2delta.npz")
    if os.path.exists(final):
        z = np.load(final, allow_pickle=True)
        if str(z["manifest_hash"]) == mhash:
            log(f"cache hit {final}; nothing to do")
            return 0
        log("existing delta bank does not match this manifest; rebuilding")

    v1 = os.path.join(arb, "query_descriptors.npz")
    if not os.path.exists(v1):
        raise RuntimeError(f"{v1} is missing; run the v1 study first - v2 builds on its bank")
    z1 = np.load(v1, allow_pickle=True)
    if str(z1["manifest_hash"]) != mhash:
        raise RuntimeError("the v1 query bank was built against a different manifest")
    have = {(key_of[k], int(c)) for k, c in zip(z1["keys"], z1["candidate"])}
    log(f"v1 bank holds {len(have):,} pairs")

    log("enumerating the pairs protocol v2 requires ...")
    need = A2.required_pairs(P, Z13, meta, toolbox_idx, domains, nested=True,
                             progress=lambda k, n, m: log(f"  {k}/{n} configurations, {m} pairs"))
    delta = need - have
    log(f"{len(need):,} required, {len(delta):,} new "
        f"(+{100 * len(delta) / max(len(have), 1):.0f}% over the v1 bank)")
    log(f"projected: the main run did {len(rows) * len(union):,} inferences in 15.4 h, so expect "
        f"about {15.4 * len(delta) / (len(rows) * len(union)):.1f} h of inference plus roughly "
        f"{len(delta) * 0.2 / 3600:.1f} h of descriptors")
    if not delta:
        log("nothing to generate")

    per_row = {}
    for q, j in delta:
        per_row.setdefault(q, set()).add(j)
    groups = {}
    for q in per_row:
        r = rows[q]
        groups.setdefault((int(r["level"]), r["family"], r["domain_name"]), []).append(q)
    groups = dict(sorted(groups.items()))
    todo = [(k, v) for k, v in groups.items()
            if not os.path.exists(os.path.join(arb, "query_shards_v2",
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
            keys, cand, desc, leak = [], [], [], []
            for q in sorted(qs):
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
            p = os.path.join(arb, "query_shards_v2", f"L{lvl}_{fam}_{dom}.npz")
            np.savez_compressed(p + ".tmp.npz", keys=np.array(keys), candidate=np.array(cand),
                                desc=np.asarray(desc, float), leak=np.asarray(leak, float),
                                manifest_hash=np.array(mhash))
            os.replace(p + ".tmp.npz", p)
            el = time.perf_counter() - t1
            log(f"  [{n:4d}/{len(todo)}] L{lvl} {fam:<12s} {dom:<16s} {len(keys):4d} pairs "
                f"{el/60:7.1f} min  eta {el/n*(len(todo)-n)/60:7.1f} min")

    shards = sorted(os.listdir(os.path.join(arb, "query_shards_v2")))
    if len(shards) != len(groups):
        log(f"{len(shards)}/{len(groups)} shards present; not assembling the delta bank yet")
        return 0
    keys, cand, desc, leak = [], [], [], []
    for s in shards:
        z = np.load(os.path.join(arb, "query_shards_v2", s), allow_pickle=True)
        if str(z["manifest_hash"]) != mhash:
            raise RuntimeError(f"shard {s} was built against a different manifest")
        keys.extend(z["keys"].tolist()); cand.extend(z["candidate"].tolist())
        desc.append(z["desc"]); leak.append(z["leak"])
    desc = np.concatenate(desc) if desc else np.zeros((0, 13))
    leak = np.concatenate(leak) if leak else np.zeros(0)
    got = {(key_of[k], int(c)) for k, c in zip(keys, cand)}
    if delta - got:
        raise RuntimeError(f"{len(delta - got)} required pairs are missing from the delta bank")
    if got & have:
        raise RuntimeError("the delta bank duplicates pairs the v1 bank already holds")
    if len(desc) and (not np.isfinite(desc).all() or not np.isfinite(leak).all()):
        raise RuntimeError("non-finite values in the delta bank")

    np.savez_compressed(final, keys=np.array(keys), candidate=np.array(cand, dtype=np.int32),
                        desc=desc, leak=leak, manifest_hash=np.array(mhash),
                        candidate_ids=np.array(union),
                        coordinate_names=np.array(R.Z13_NAMES))
    log(f"wrote {final}  {len(keys):,} new pairs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
