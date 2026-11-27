# Scope and provenance

This repository is a separate copy of the collaborative source bundle maintained by Giovanni
Nocerino, shared with his permission. It starts from the tracked tree at source commit `1cbfb06`
(11 November 2026), with a fresh public history. The original private repository and its history have not been changed.

## What is included

- `src/`, `lib/`, and `tools/`: descriptor, routing, analysis, and figure scripts.
- `raw/`, `csv/`, `tables/`, and `figures/`: frozen tensors and analysis outputs, with file hashes
  in `MANIFEST.json` for the source bundle.
- `experiments/`: scripts and selected frozen outputs documenting GPU stages. As its README
  explains, the full training/inference pipeline also requires external images, model checkpoints,
  and the original artifact tree.
- `demo/` and `deploy/`: a runnable classical-denoiser example and a lookup table for selection
  among the network pools. The network checkpoints are not redistributed.

## Current manuscript coverage

The current manuscript contains newer JPEG results using FBCNN as an
additional candidate. Giovanni supplied the subsequent quality 20/10/5 JPEG code and frozen
outputs separately; they are under `experiments/jpeg_specialist/`, together with the saved
Table 25 CSVs. The `strong_jpeg.py analyze` command regenerates those CSVs from frozen tensors
without a checkpoint. Its earlier JPEG analyses use a different quality set and must not be
substituted for this experiment. The PCA script for the new-corruption panel is under
`tools/paper_appendices/`. The FBCNN implementation and checkpoint must be obtained from the
official third-party release, as documented in the README. The manuscript PDF is not included;
a public preprint link will be added on release.

`notebooks/09_new_conditions_checks.ipynb` incorporates the corrected 13 November analysis of
SIDD validation blocks and the available new corruption conditions. Unlike the figure notebooks,
this check notebook was written directly without a `tools/build_*.py` generator. It does not
produce the later JPEG/FBCNN results or the complete Figure 10 by itself; use the supplementary
scripts and tensors noted above for the JPEG cohort.

The source bundle’s demo photograph had no recorded provenance, so this copy uses only the
generated synthetic demo panel.

The build instructions in the README apply to results for which frozen inputs are present. No
photograph datasets or third-party model weights are included. Please consult the public preprint
once released for the final result set and citation.

The current manuscript's descriptor ablation extends the original four-pool analysis: it
combines the lag-one correlation and radial-band groups and reports an all-36-candidate column.
The supplementary `tools/paper_appendices/ablation_merged.py` and `ablation_union.py` reproduce
those additional rows. They are later analyses and print their results to standard output.
