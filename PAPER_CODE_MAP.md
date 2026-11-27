# Finding the analyses

The manuscript has changed since this bundle's original figure numbering. Use the claim and
protocol below to locate an analysis; do not assume `fig8` in a filename means Figure 8 in the
current manuscript.

| Manuscript topic | Code and stored output | Coverage in this copy |
| --- | --- | --- |
| D13 descriptor and routing rule | `lib/d13_final.py`, `lib/loaders.py`, `src/noisefp/` | Included; `python lib/d13_final.py` checks the standalone and original implementations. |
| Held-out synthetic routing gains and selection baselines | `tools/build_00a.py`, `tools/build_00d.py`, `tools/run_nb.py`, `csv/main_routing.csv`, `csv/selection.csv` | Included from frozen tensors. |
| Merged 36-candidate pool | `tools/merged_pool.py`, `csv/merged_pool.csv`, `notebooks/09_new_conditions_checks.ipynb` | Included; the notebook checks gain by corruption family. |
| SIDD validation and reference addition | `tools/sidd_cover_heldout.py`, `lib/sidd.py`, `csv/sidd_covering.csv`, `notebooks/09_new_conditions_checks.ipynb` | Included; distinguish 1,280 validation blocks from 320 reference patches. |
| Descriptor ablation | `tools/ablation_d13.py`, `csv/ablation_d13.csv`, `csv/ablation_d13_family.csv` | Partly included: four original pools, with lag-one correlation and radial bands as separate groups. The manuscript's five-group tables and all-36 column are not in this copy. |
| Learned router and descriptor comparisons | `tools/learned_router.py`, `tools/learned_router_union.py`, `tools/liu_embedding.py`, their `csv/` outputs | Included; generating the learned embeddings from scratch requires the separate GPU inputs. |
| MoCE-IR comparison | `tools/moceir_column.py`, `csv/moceir_column.csv`, `experiments/moceir/` | Analysis and frozen scores included; checkpoint is not redistributed. |
| Out-of-support coverage flag | `tools/coverage_flag.py`, `csv/coverage_flag.csv`, `notebooks/09_new_conditions_checks.ipynb` | Included for cohorts with stored descriptors; the later quality 20/10/5 JPEG cohort is absent. |
| Poisson–Gaussian and earlier JPEG conditions | `tools/poisson_gaussian_conditions.py`, `tools/jpeg_conditions.py`, `tools/jpeg_clean.py`, their `csv/` outputs and frozen `experiments/` arrays | Included for the conditions these scripts define; these do not reproduce the later JPEG/FBCNN study. |
| Manuscript Figure 10 JPEG panel; Figure 8 JPEG example; Appendix O Table 25 | FBCNN inference, quality 20/10/5 tensors, labels, and plotting artifacts | **Not included.** Do not substitute the earlier quality 90–10 JPEG analyses or the partial PCA plots. |

The frozen input hashes are recorded in `MANIFEST.json`. GPU inference needs the external
datasets and model checkpoints documented in `experiments/README.md`.
