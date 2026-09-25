# Pending: the Hybrid column of the reference-free table

**What lands here:** ten files, `scores_mixed_best_18_<domain>.npz`, one per content domain, in the
same schema as `FINAL/raw/nr_scores/` — `PSNR (26,30,18)`, `S_<metric> (26,30,18)` for niqe,
brisque, topiq_nr, musiq, clipiqa+, arniqa and sure, plus `Snoisy_<metric>` and `sigma_mad`.

**Produced by:** `specialists_v2/niqe_v2.py score --pools mixed_best_18`, cluster job 663305,
roughly 67 minutes per domain. It is the last GPU work of the project.

**Bring it down with:**

    rsync -avz <cluster>:<path>/specialists_v2/results/nr_scores/scores_mixed_best_18_*.npz \
        FINAL/raw/pending/hybrid_nr/

`loaders.load_nr_scores("mixed_best_18", domains)` looks in this directory as well as in
`raw/nr_scores/`, so nothing else needs editing: it returns `None` until all ten files are here and
the arm table then fills in by itself. Run `python tools/make_manifest.py` afterwards.

**Gate before using it:** the loader checks the metric set against the other pools, and the scoring
script checks the recomputed PSNR against the frozen tensor to `--ref-tol` 0.05 dB (the observed
drift on already-scored pools is 6e-3 to 9e-3 dB, from MPS against CUDA).
