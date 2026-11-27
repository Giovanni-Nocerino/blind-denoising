# Pending: SIDD Small scored with the v2 specialists

**Why it is pending.** The SIDD *validation* table is already recomputed with the v2 specialists
(`FINAL/raw/sidd/sidd_validation.npz`). The *covering-the-hole* row is not: it still combines a v1
selection table with v2 scoring, and must either be rerun or dropped from the paper. It cannot be
recomputed on CPU — it needs the fourteen v2 specialists run on the SIDD Small patches.

**The input already exists and is verified:** `specialists_v2/sidd_small_pack.npz`,
320 patches of 256x256 with their ground truth, internal content hash `07383e83774f`.
It is 121 MB and is deliberately *not* copied into FINAL/: it is a GPU input, not analysis
evidence. Ship it to the cluster and score it there.

**What lands here:** `sidd_small_v2.npz` with `P (320, 14)`, `names (14,)` and `ids (320,)`,
in the same schema as `raw/sidd/sidd_validation.npz`.

`loaders.pending()["sidd_small_v2"]` reports whether it has arrived; `loaders.load_sidd()` carries
the same flag, so the SIDD notebook can print the covering-the-hole row or state that it is
withheld. Run `python tools/make_manifest.py` afterwards.
