# Blind Denoiser Selection Without Noise Identification — code and analysis

Code and frozen analysis artifacts for the collaborative research project *Blind Denoiser Selection
Without Noise Identification*. The analysis scripts recompute the included results from stored
tensors on a CPU; the image demo also runs a classical denoiser. This repository accompanies a
preprint in preparation. The JPEG/FBCNN experiment and ablation scripts are supplied
under `experiments/jpeg_specialist/` and `tools/paper_appendices/`; their frozen outputs permit
CPU analysis without redistributing the third-party model. See [RELEASE_NOTES.md](RELEASE_NOTES.md) for the exact scope and
[PAPER_CODE_MAP.md](PAPER_CODE_MAP.md) to find the included analyses.

The manuscript authors, in order, are Giovanni Nocerino, Matteo Colantoni,
Rubén Sánchez-García, and Luciano Dyballa. The source bundle was maintained in
Giovanni Nocerino's repository and is copied here with his permission. This release
includes the manuscript analyses and a deployment demo. Individual contributions should not be
inferred from the manuscript author order.

Paper: public preprint link to be added when available.

## JPEG/FBCNN experiment

The quality 20/10/5 JPEG tensors and FBCNN scores are under
`experiments/jpeg_specialist/strong/`; the saved Table 25 analyses are under
`experiments/jpeg_specialist/results/`. Recompute the CSVs from frozen inputs on a CPU:

```bash
python experiments/jpeg_specialist/strong_jpeg.py analyze
```

To **rescore images**, obtain ImageNette, the project's specialist checkpoints, and the
third-party FBCNN colour model. The model and its weights are not redistributed here.
Download them from the [official FBCNN repository](https://github.com/jiaxi-jiang/FBCNN)
and its [v1.0 release](https://github.com/jiaxi-jiang/FBCNN/releases/tag/v1.0):

```bash
git clone https://github.com/jiaxi-jiang/FBCNN.git ../FBCNN
mkdir -p ../FBCNN/model_zoo
curl -fL https://github.com/jiaxi-jiang/FBCNN/releases/download/v1.0/fbcnn_color.pth \
  -o ../FBCNN/model_zoo/fbcnn_color.pth
shasum -a 256 ../FBCNN/model_zoo/fbcnn_color.pth
# Expected: 8b0e4ef23d59cf7ac934a342cb31a17619e4fa4a0b3374a9d78c5174312387e8
export FBCNN_REPO="$(cd .. && pwd)/FBCNN"
export IMAGENETTE_ROOT=/path/to/imagenette
export SPECIALISTS=/path/to/specialist/weights
python experiments/jpeg_specialist/strong_jpeg.py score --device cuda
```

`score_route.load_fbcnn` refuses a checkpoint with a different SHA-256 digest. The
experiment uses the released model without fine-tuning, blind to JPEG quality.
FBCNN is credited to Jiang, Zhang and Timofte (ICCV 2021); its official code is
Apache-2.0 licensed. Rescoring also requires the image and specialist inputs
described above; `analyze` requires none of them.

The standalone `score_route.py` subcommands require intermediate specialist files that
are not distributed in this copy. Use the documented `strong_jpeg.py analyze` command
to reproduce the included JPEG tables from frozen inputs.

## Idea and results

The question is which denoiser to apply when the corruption is unknown and a clean image is not
available. Rather than classify the corruption or run every candidate and score the outputs, the
method describes the noisy image by thirteen statistics, retrieves a nearby labeled calibration
image, and applies that image's preferred denoiser. The calibration labels come from denoising
known reference images; deployment uses one denoiser call. On the held-out synthetic conditions in
the manuscript, routing recovers 43–66% of the available oracle improvement in the three pools
with a gap above 2 dB. These results are group findings; the code history does not identify each
person's contribution to every experiment.

## Try the demo

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python tools/check_demo.py
python demo/route.py path/to/noisy.png --out - --json
```

The `--out -` example reports a selection without writing an output image. For your own noisy
image, run `python demo/route.py path/to/noisy.png`; the classical pool also writes its denoised
output. The network pools report a selection but cannot run their missing checkpoints.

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
    csv/             analysis outputs included in this release, one file per claim family
    tables/          the .tex tables, written by the same call that writes the CSV
    figures/         the figures
    experiments/     the scripts that produced the frozen tensors (GPU stages)
    reference/       frozen protocol files the analysis reads
    demo/            route one image of your own: the method, applied (demo/README.md)
    deploy/          the routing table demo/ needs, built by tools/build_deploy_table.py

`src/` carries one copy of every module. The `noisefp` package and the flat benchmark modules sit
side by side, so a single entry on `sys.path` serves both; `lib/loaders.src_dir()` returns it.

## Routing an image of your own

    pip install -r requirements.txt
    python tools/build_deploy_table.py        # once
    python demo/route.py noisy.png

`demo/route.py` computes D13 on an image you supply, retrieves the nearest calibration condition and
applies the denoiser that condition prefers. The classical pool runs out of the box; for the three
network pools the script reports the denoiser it would use and stops, since their checkpoints are
not shipped — the selection itself needs none of them.

![synthetic routing example](demo/example_panel.png)

This generated example shows routing under banding noise. The worked checks in `demo/README.md`
include cases where the selected denoiser loses to a fixed candidate; the route is not guaranteed
to be optimal for each image.

    image              the noisy image: grayscale or RGB, anything Pillow opens. The only
                       required argument. Routing uses no reference and no noise estimate.
    --pool POOL        classical_11 (default, runs here), specialists_14, sota_8, mixed_best_18.
                       Retrieval is identical across pools; only the condition -> denoiser
                       lookup differs.
    --out PATH         where the denoised image goes. Default <image>_routed.png; '-' writes
                       nothing, which is what you want when only the selection matters.
    --panel PATH       also write a side-by-side panel, captioned with the retrieved condition
                       and its distance. The extension picks the format.
    --clean PATH       a clean reference, if you have one. Never used for routing: it only adds
                       PSNR for the input, the routed result and the fixed baseline.
    --oracle           with --clean, run every candidate too and report the gap to the best one.
                       Needs the reference, so it is a diagnostic and not a deployment mode.
    --json             the full report as JSON: the thirteen named coordinates, the five nearest
                       conditions with distances, the candidate list, and a `runnable` flag.

By default exactly one denoiser runs, the selected one. `--clean` adds the fixed baseline so the
comparison can be printed, and `--oracle` runs the whole pool. The image written is always the
routed one: choosing a better result would take the reference the method does not have.

`demo/README.md` goes through all of this in full, including the one way the deploy-time table
differs from the paper's per-fold protocol and the two things that will mislead you.
`python tools/check_demo.py` exercises the whole path in five seconds.

This is the deployed form of the method, not a published result: nothing under `csv/`, `tables/` or
`figures/` is computed from `deploy/routing_table.npz`.

## What is not in this bundle

**The photographs.** The synthetic benchmark is built from an ImageNet subset and the real-noise
experiment from the SIDD validation set; both are public and neither is redistributed here. They
are not needed: every tensor computed from them is under `raw/`, and the analysis reads those.
The image manifests under `raw/sensitivity*/` give the sha256 of each photograph used, so the
exact image set can be reconstructed from a public copy.

**DIV2K training images.** The specialist networks were trained on DIV2K images. The scripts under
`experiments/specialists/` document that stage, but the image data is not redistributed here.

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
implementation, `lib/d13_final.py`. Parts of the code still carry the earlier name `Z13`.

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
