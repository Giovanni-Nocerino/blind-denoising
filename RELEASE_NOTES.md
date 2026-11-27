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
additional candidate and reports a gap within 0.25 dB of the per-image oracle. The copied source
tree has neither FBCNN code nor its corresponding frozen outputs. Its older JPEG analyses are a
different experiment; they must not be presented as reproducing the FBCNN result. Figure 10’s
JPEG panel and some accompanying plots are also newer than the tracked source snapshot. The
manuscript PDF is not included; a public preprint link will be added on release.

`notebooks/09_new_conditions_checks.ipynb` incorporates the corrected 13 November analysis of
SIDD validation blocks and the available new corruption conditions. Unlike the figure notebooks,
this check notebook was written directly without a `tools/build_*.py` generator. It does not
produce the later JPEG/FBCNN results or the complete Figure 10.

The source bundle’s demo photograph had no recorded provenance, so this copy uses only the
generated synthetic demo panel.

The build instructions in the README apply to results for which frozen inputs are present. No
photograph datasets or third-party model weights are included. Please consult the public preprint
once released for the final result set and citation.

The current manuscript's descriptor ablation also extends beyond the included four-pool ablation:
it combines the lag-one correlation and radial-band groups and reports an all-36-candidate column.
Those five-group tables are not reproduced by `tools/ablation_d13.py` or its CSVs in this copy.
