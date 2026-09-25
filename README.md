# Which Denoiser? Blind Selection from Noise Structure — code and analysis

Everything the paper reports is produced by the code in this bundle from tensors that already
exist. No GPU, no denoiser call, no training: the analysis runs on a laptop CPU in a few minutes.

## Two rules

1. **Anything that is a descriptor or a statistic is recomputed here from scratch.**
   `lib/d13_final.py` is a standalone reimplementation of D13 that imports nothing from
   `src/noisefp/`, so an edit upstream cannot silently move a published number. Its self-test
   compares the two implementations over the seventeen coordinates and reports the maximum
   absolute difference, which is zero.
2. **Anything that needed a GPU or a denoiser call is imported frozen**, from `raw/`, hashed in
   `MANIFEST.json`, and never regenerated. The loaders verify shape, candidate order, domain
   order and condition order, and raise rather than align two objects that were indexed
   differently — the failure mode that produced an impulse-mask bug earlier in this work.

A third rule governs the notebooks: `00a`–`00d` compute and write `csv/`, and the figure
notebooks read `csv/` and nothing else. A figure and a table therefore cannot disagree.

## Layout

    raw/             the frozen tensors: PSNR, descriptors, SIDD caches. Read-only evidence
    src/noisefp/     the descriptor, the corruption generators, the parametric design
    src/             fpcore, run_all, rgbnoise, munet, paths — the benchmark modules
    lib/             the analysis library: loaders, bootstrap, routing, geometry, SIDD
    tools/           the scripts that turn raw/ into csv/, tables/ and figures/
    notebooks/       generated from tools/build_*.py by tools/nbwrite.py — not the source
    csv/             every number the paper quotes, one file per claim family
    tables/          the .tex tables, written by the same call that writes the CSV
    figures/         the figures
    experiments/     the scripts that produced the frozen tensors (GPU stages)
    reference/       frozen protocol files the analysis reads

`src/` carries one copy of every module. The `noisefp` package and the flat benchmark modules sit
side by side, so a single entry on `sys.path` serves both; `lib/loaders.src_dir()` returns it.

## What is not in this bundle

**The photographs.** The synthetic benchmark is built from an ImageNet subset and the real-noise
experiment from the SIDD validation set; both are public and neither is redistributed here. They
are not needed: every tensor computed from them is under `raw/`, and the analysis reads those.
The image manifests under `raw/sensitivity*/` give the sha256 of each photograph used, so the
exact image set can be reconstructed from a public copy.

**The denoiser checkpoints and the full artifact tree.** `experiments/` documents how the tensors
under `raw/` were produced, but rerunning those stages needs a GPU, the checkpoints, and the
complete artifact tree of the original repository. Point `ZOO_ROOT` at that tree to reach it; by
default it resolves to `reference/`, which holds only the protocol files the analysis reads.

## A note on how raw/ is stored

The arrays are stored as written, in double precision, and no value has been rounded, truncated or
re-encoded. The only change made for distribution is that the `.npz` files originally written with
`numpy.savez` were rewritten with `numpy.savez_compressed`, which is the same container with
deflate turned on: 82 MB becomes 69 MB, `numpy.load` reads both identically, and nothing needs to
be unpacked before running anything. Every array was compared before and after, and the whole
analysis was rerun: every file under `csv/` came out byte-for-byte identical. `MANIFEST.json`
records the sha256 of the files as they are shipped.

## Build order

    python tools/make_manifest.py            # hashes raw/; 00a reads the result
    for n in a b c d: python tools/build_00$n.py
    for n in 00a_discrete 00b_studies 00c_sensitivity 00d_decision:
        python tools/run_nb.py notebooks/$n.ipynb
    python tools/coverage_flag.py
    python tools/parametric_severity_order.py
    python tools/parametric_direction_mechanism.py
    python tools/sidd_ab_decomposition.py
    python tools/sidd_band_granularity.py
    python tools/sidd_cover_heldout.py
    python tools/pca_families.py             # writes csv/pca_families.csv, read by figure 8
    python tools/build_fig_0127.py ; build_fig_03.py ; build_fig_04.py ; build_fig_05.py
    python tools/build_fig_08.py
    python tools/build_table_parametric_s3.py        # before the next one
    python tools/build_table_parametric_by_family.py
    for n in 01 02 03 04 05 07 08: python tools/run_nb.py notebooks/${n}_*.ipynb

`tools/check_figures.py` does the figure half of that on its own: it empties `figures/`, reruns
the five builders and the seven figure notebooks, and checks that what lands is exactly the set
the bundle expects. `fig1_pipeline.pdf` is the one it cannot rebuild, because the photograph
it crops is not redistributed here; set `PIPELINE_SOURCE` to any image to rebuild it.

`build_00c.py` does not rerun the sensitivity experiment; it reads the frozen results under
`raw/sensitivity_300/`. Regenerating those tables is seconds, regenerating the experiment is
hours of CPU.

## The descriptor

D13 is thirteen coordinates: nine from a four-phase 2x2 pixel-shuffle residual (`marg_var`,
`marg_skew`, `marg_kurt`, `sig_slope`, `spat_rlag01`, `freq_band0..3`) and four from a
deconvolved noise PSD of the unweighted luminance (`peak_prom`, `line_frac`, `ang_conc`,
`anisotropy`). Z17 is the superset with eight radial bands. The deploy transform, `log(marg_var)`
and `asinh(marg_kurt)`, is applied before the per-fold z-score and is part of the descriptor
everywhere here; `scale="none"` exists only to reproduce an earlier number on request.

**On the name.** The paper calls the descriptor D13, and so does this bundle's own
implementation, `lib/d13_final.py`. Parts of the code still carry the earlier name `Z13`: the
generator-side modules `src/noisefp/z13.py` and `src/noisefp/z17.py`, the frozen tensors
`raw/parametric/z13.npz` and `raw/discrete/z17_discrete.npz`, the symbols `Z13_INDEX` and
`z13_from_z17`, and the arm labelled `Z13` in `csv/arms.csv` and the tables. They are the same
object under an older name. They were deliberately left alone: renaming a frozen tensor would
break the hashes recorded in `MANIFEST.json`, and renaming an arm label would move strings the
paper quotes. Read `Z13` as `D13` everywhere; `Z17` is the seventeen-coordinate superset that
D13 is sliced from.

Routing, in `lib/loaders.fold()`: standardise on the fold's references only, never the queries;
1-NN in that space; then index the candidate table by the retrieved reference's condition. The
query's own label never enters the decision.

## Aggregation

The unit is a cell: one (content domain, photograph identity, condition), equal weight. A gain is
the mean per-cell difference against the calibration-fixed candidate. Intervals come from a paired
cluster bootstrap over content domains and photograph identities jointly, 5000 replicates, seed
20260915. The SIDD study uses a cluster bootstrap over the 40 photographs instead, seed 20260917,
because blocks of one photograph share a scene and are not independent.

Calibration is the first fourteen conditions, held-out the remaining twenty-six. No mixture is in
calibration; every primitive family is.

## Environment

See `requirements.txt`. The analysis is deterministic given the frozen tensors; the only version
sensitivity observed is in the last few significant digits of p-values, from the BLAS behind
numpy, and it affects no reported figure.
