# Finding the analyses

Manuscript figure numbering differs from some filenames in this bundle. Use the claim and
protocol below to locate an analysis; do not assume `fig8` in a filename means Figure 8 in the
current manuscript.

| Manuscript topic | Code and stored output | Coverage in this copy |
| --- | --- | --- |
| D13 descriptor and routing rule | `lib/d13_final.py`, `lib/loaders.py`, `src/noisefp/` | Included; `python lib/d13_final.py` checks the standalone and original implementations. |
| Held-out synthetic routing gains and selection baselines | `tools/build_00a.py`, `tools/build_00d.py`, `tools/run_nb.py`, `csv/main_routing.csv`, `csv/selection.csv` | Included from frozen tensors. |
| Merged 36-candidate pool | `tools/merged_pool.py`, `csv/merged_pool.csv`, `notebooks/09_new_conditions_checks.ipynb` | Included; the notebook checks gain by corruption family. |
| SIDD validation and reference addition | `tools/sidd_cover_heldout.py`, `lib/sidd.py`, `csv/sidd_covering.csv`, `notebooks/09_new_conditions_checks.ipynb` | Included; distinguish 1,280 validation blocks from 320 reference patches. |
| Descriptor ablation | `tools/ablation_d13.py`, `tools/paper_appendices/ablation_merged.py`, `tools/paper_appendices/ablation_union.py` | Included: the six-group analysis, merged spatial-correlation group, and all-36 pool can be recomputed from frozen tensors. The supplementary scripts print rows rather than writing tables. |
| Learned router and descriptor comparisons | `tools/learned_router.py`, `tools/learned_router_union.py`, `tools/liu_embedding.py`, their `csv/` outputs | Included; generating the learned embeddings from scratch requires the separate GPU inputs. |
| MoCE-IR comparison | `tools/moceir_column.py`, `csv/moceir_column.csv`, `experiments/moceir/` | Analysis and frozen scores included; checkpoint is not redistributed. |
| Out-of-support coverage flag | `tools/coverage_flag.py`, `csv/coverage_flag.csv`, `notebooks/09_new_conditions_checks.ipynb`, `tools/paper_appendices/pca_new_conditions.py` | Included for the quality 20/10/5 JPEG cohort and other stored cohorts; the figure script computes a 45.22% JPEG flag rate. |
| Poisson–Gaussian and baseline JPEG conditions | `tools/poisson_gaussian_conditions.py`, `tools/jpeg_conditions.py`, `tools/jpeg_clean.py`, their `csv/` outputs and frozen `experiments/` arrays | Included for the conditions these scripts define; these do not reproduce the quality 20/10/5 JPEG/FBCNN study. |
| Figure 3 routing examples over the 36 candidates | `tools/build_fig_routing_example.py`, `experiments/routing_example/outputs.npz`, `experiments/jpeg_specialist/fig_example_jpeg.py`, `figures/fig_routing_example_36{,_jpeg}.{pdf,png}` | Included. `render` redraws the impulse and mixture rows on a CPU from the stored outputs and ImageNette; the JPEG quality 5 row needs ImageNette, SCUNet and FBCNN. Both scripts check the routing decision and the frozen PSNR before drawing. |
| Merged-pool baselines (selectors, SIDD, flag, Liu, control) | `tools/merged_pool_baselines.py`, `csv/merged_pool_baselines.csv`, `tables/merged_pool_baselines.tex` | Included from frozen tensors; each published pool must reproduce its CSV first. |
| Figure 10 new-corruption PCA and Appendix O Table 25 | `experiments/jpeg_specialist/{strong_jpeg.py,score_route.py,strong/,results/}`, `tools/paper_appendices/pca_new_conditions.py`, `notebooks/09_new_conditions_checks.ipynb` | JPEG/FBCNN routing CSVs regenerate from frozen tensors; rescoring requires external images and weights. The included PCA script uses calibration and held-out Gaussian/Poisson conditions together, producing a Poisson–Gaussian to Poisson centroid distance of 0.24 in panel B. The manuscript's calibration-only 0.18 comparison is reproduced in notebook 09; do not treat the included panel B graphic as an exact reproduction of the manuscript panel. The coverage percentages in panel C match the manuscript. |
| Appendix L learned alternatives | `tools/paper_appendices/{learned_router_table.py,router_comparison_plot.py}` | Formatting and comparison scripts added; underlying analyses were already included. |

The frozen inputs, including the supplement, are recorded in `MANIFEST.json`; the JPEG tensors
also have `experiments/jpeg_specialist/SHA256SUMS`. GPU inference needs the external
datasets and model checkpoints documented in `experiments/README.md`.
