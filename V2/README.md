# V2: mixtures and the dscon descriptor (journal version, work in progress)

This folder holds what was added after the conference version for the journal version.
**The story, the headline numbers and the paper plan are in [`OUTLINE.md`](OUTLINE.md).**

1. **A mixture benchmark**: 45 pairs of noise families, 13,500 cells.
2. **dscon**: a new 7-coordinate descriptor, built so that white noise reads zero.
3. **One covered reference bank**, evaluated on every benchmark at once: parametric, mixtures, JPEG,
   Poisson + read noise, SIDD.
4. **FBCNN as a 37th candidate**.
5. **Calibration references** on the bank photographs, and the journal scope (section 4.6).
6. **dscon + γ, routed with 5-NN**: the adopted journal descriptor (section 4.7).

The rest of the repository is unchanged and still reproduces the paper. Nothing in V2 is used by
the code outside V2.

## 1. The routing setup (unchanged)

- **Reference bank.** 60 parametric conditions: 10 families × 6 levels, 18,000 cells on
  photographs 31-60 of each ImageNette domain.
- **Candidates.** Each cell is labelled with its best candidate by mean PSNR. The pool is
  Union-36, plus FBCNN where stated.
- **Routing.** A query is standardised on the references and routed to its nearest reference
  (1-NN), whose denoiser is applied.
- **Folds.** Leave one domain out: a query never sees references from its own domain.
- **Baseline.** Every gain is a PSNR difference against calibration-fixed, which is
  `S_SCUNet_real` in every fold.
- **Confidence intervals.** 95% paired bootstrap over domains and photographs (5,000 draws, seed
  20260915). For SIDD it is a cluster bootstrap by scene.
- **Out-of-support flag.** QDA with Ledoit-Wolf covariance. A query is flagged when its score is
  above the 99th percentile of the bank's own held-out cells; a flagged query falls back to the
  fixed denoiser.

## 2. The mixture benchmark (`mixtures_v1/`)

**Generation.** `y = clip(x + n_A(x) + n_B(x), 0, 255)`.
- There are 45 pairs from the 10 parametric families, both at parametric level 3.
- Each field is computed on the clean photograph with the parametric suite's own generator.
  Impulse noise is applied last, as pixel replacement.
- The photographs are positions 1-30 of each domain, disjoint from the bank (31-60).
  10 domains × 30 photographs × 45 pairs = 13,500 cells.
- Each cell has its own seed and a fingerprint in `manifest.csv`; every regenerated cell is
  checked against it.

**Scoring.** All 36 candidates were scored on the GPU (`score_mixtures.py`, `mixtures.sbatch`).
NIQE, CLIP-IQA+ and SURE were scored too, as no-reference selectors. A gate first reproduces the
frozen PSNR of ten parametric cells for every candidate.

**Strata.** They are fixed by the component families, before looking at the results:
- impulse: 9 pairs;
- banding or anisotropic, no impulse: 15 pairs;
- other: 21 pairs.

"Sensor/ISP 8" is a secondary subset, defined after seeing the D13 results. Its 8 pairs are
gaussian+poisson, gaussian+banding, poisson+banding, gaussian+impulse, poisson+impulse,
gaussian+correlated, poisson+correlated and gaussian+speckle.

## 3. dscon (`descriptor/`)

**Design principle.** Every coordinate except the level is an excess over white noise.
- Each channel is despiked: impulses are replaced by the 3×3 median.
- Each channel is decomposed into orthonormal Haar bands. White noise has the same variance in
  every band, scale and orientation.
- Variances are measured on a flat-scene mask with MAD², with a floor of 1 (8-bit units squared).
- A log-ratio of a band's variance to the level-1 diagonal band is therefore about 0 for white
  noise of any strength. It moves only when the noise has spatial structure.

**Definitions.** `V(b)` is the MAD² variance of Haar band `b` on the flat mask, and `D1` is the
level-1 diagonal band.

| coordinate | definition | what it reads |
|---|---|---|
| `corr_amount` | mean of `log((V+1)/(V(D1)+1))` over D2, D3, R3, C3 (level-2 diagonal; level-3 diagonal, row, column) | how much spatially correlated noise there is |
| `corr_scale` | `tilt_d3 - tilt_d2` | > 0 low-pass correlation; < 0 band-pass at scale 2 (annular) |
| `corr_orient` | `((row_exc - col_exc) + (tilt_r3 - tilt_c3)) / 2` | signed orientation, fine and coarse (banding, anisotropic) |
| `fine_hv` | `(row_exc + col_exc) / 2`, with `row_exc = log((V(R1)+1)/(V(D1)+1))` | excess of horizontal and vertical detail over diagonal at level 1 |
| `marg_var` | D13's level coordinate (`lib/d13_final.py`) | noise strength |
| `imp_frac` | log10 fraction of pixels that are a 4-MAD outlier against their 3×3 median and at 0-2 or 253-255, in at least two channels | impulse noise |
| `clip_frac` | log10 fraction of pixels at 0-2 or 253-255 | saturation |

`descriptor/dscon.py` gives `descriptor(img) -> 7 values`. It runs on the CPU, is deterministic
and needs no training. The underlying band statistics are in `descriptor/stats_lib.py`.

These two files are frozen. `dscon_freeze.json` records their sha256 together with that of
`lib/d13_final.py`. The seven coordinates were chosen with `mixtures_v1/decision_search.py` on the
existing cells; the objective is to reproduce the best-candidate decision, not to separate noise
classes. They were then frozen before the OOD and FBCNN evaluations.

Quick check, from the repository root:

    python V2/descriptor/example_dscon.py

## 4. Results

All results use the frozen dscon, pool 36 (+ FBCNN in 4.4), against calibration-fixed SCUNet.
D13 is the conference descriptor.

### 4.1 Parametric benchmark (the paper's protocol, only the descriptor swapped)

| descriptor | S1 interpolation | S2 extrapolation up | S3 extrapolation down | E3 = S1 - (S2+S3)/2 |
|---|---|---|---|---|
| D13 | +2.38 [+1.97, +2.69] | +1.95 [+1.66, +2.16] | +1.12 [+0.78, +1.35] | +0.85 |
| dscon | +2.54 [+2.34, +2.73] | +2.14 [+1.96, +2.29] | +1.80 [+1.67, +1.93] | +0.57 |
| dscon - D13 | +0.16 [-0.03, +0.42] | +0.19 [+0.08, +0.35] | +0.68 [+0.45, +0.96] | -0.28 [-0.41, -0.13] |

Headroom (oracle - fixed) is 3.42 on S1, 2.96 on S2 and 3.67 on S3. The largest gain is
extrapolation to weaker noise (S3), so the extrapolation penalty E3 shrinks. Source:
`mixtures_v1/results/param_desc.csv`.

### 4.2 Mixtures, bank of single families only

| subset | cells | fixed (dB) | oracle | D13 | dscon |
|---|---|---|---|---|---|
| all 45 pairs | 13,500 | 24.99 | +1.57 | -0.12 [-0.40, +0.09] | +0.62 [+0.42, +0.78] |
| impulse (9) | 2,700 | 20.18 | +4.87 | +3.42 | +3.59 [+2.95, +4.05] |
| banding/anisotropic (15) | 4,500 | 23.86 | +1.42 | -0.21 | +0.48 [+0.40, +0.55] |
| other (21) | 6,300 | 27.85 | +0.26 | -1.56 | -0.55 [-0.74, -0.38] |
| sensor/ISP 8 (secondary) | 2,400 | 24.35 | +1.43 | +0.20 | +0.43 [+0.23, +0.60] |

The no-reference selectors on all 45 pairs: NIQE -1.48, CLIP-IQA+ -0.21, SURE -4.76.

- **Counts.** dscon is positive on 24 of 45 pairs (D13: 21) and better than D13 on 36.
- **Correlated and annular pairs.** The largest D13 losses were when a white component was paired
  with an annular or correlated one, -3 to -5 dB. dscon reduces them to between -0.04 and -1.75 dB.
- **Still negative.** correlated+annular -2.34, gaussian+correlated -1.75, uniform+correlated
  -1.56 and poisson+correlated -1.50.
- **Why those pairs fail.** For these pairs the generalist is already within 0.2 dB of the oracle.
  The nearest single-family reference sends them to a specialist that leaves the structured
  component. Per pair: `mixtures_v1/results/route_dscon_pairs.csv`.

### 4.3 Covering: labelled references for what the bank does not hold

**Covered bank.** It is the 60 parametric conditions plus labelled references:
- mixture cells, labelled by pair;
- JPEG cells, labelled by quality;
- SIDD Small, labelled by ISO band.

**Exclusions.** A query never sees its own domain. It also never sees its own level (singles),
its own pair (mixtures) or its own JPEG quality. SIDD validation is disjoint from SIDD Small.

**Outputs.** One bank for every benchmark. `mixtures_v1/cover_ood.py` writes `cover_ood.csv`
(pool 36) and `cover_ood_37.csv` (pool 37).

### 4.4 Every benchmark, pool 37 (FBCNN added)

| query | oracle | D13, bank | D13, covered | dscon, bank | dscon, covered |
|---|---|---|---|---|---|
| single noises, unseen level | 3.31 | +2.15 | +1.68 | +2.41 | +2.22 [+2.03, +2.40] |
| mixtures, unseen pair | 1.57 | -0.12 | +0.43 | +0.62 | +0.84 [+0.71, +0.94] |
| noise + JPEG, unseen quality | 0.14 | -5.26 | -2.89 | -4.32 | -2.25 [-2.79, -1.79] |
| JPEG alone, unseen quality | 2.21 | -2.88 | -0.93 | -2.21 | -0.27 [-0.53, -0.03] |
| Poisson + read (not covered) | 0.13 | -0.34 | -0.43 | -0.61 | -0.60 [-0.93, -0.37] |
| SIDD validation (1,280 blocks) | 5.05 | -10.43 | +4.72 | -7.87 | +3.71 [+2.64, +4.78] |

**FBCNN (the 37th candidate)** is scored on every cell set.
- It is never the best candidate outside JPEG alone, so adding it changes only that row:
  -0.59 → -0.27 with dscon, oracle 1.93 → 2.21.
- With JPEG-alone references only, dscon reaches +0.40 [+0.11, +0.69]; FBCNN is chosen in 49% of
  cells (`cover_ood_jclean37.csv`). The quality labels pool noise+JPEG and JPEG-alone references,
  and on that pool the best candidate is often not FBCNN.

**The flag.** With the bank alone, the flag fallback improves dscon only on noise+JPEG
(-4.32 → -3.70) and JPEG alone (-2.21 → -1.29), and helps D13 on SIDD (-10.43 → -4.47). With the
covered bank the flag almost never fires (≤ 5.5%).

### 4.5 A prudent rule (D13, for reference)

k-NN vote with fallback to fixed (`prudent_rules.py`). The rule was chosen on the bank alone and
then applied once to the mixtures. It gains +0.09 [+0.05, +0.14] over 1-NN on the mixtures.

### 4.6 Calibration references and the journal scope (1 December 2026)

**Calibration references** are built once on the bank photographs 31-60, which are never queried,
and scored on all 37 candidates (`calibration.py`, `cal.sbatch`; the parametric and FBCNN gates
pass; every regenerated cell is fingerprint-checked):
- mixtures: the 45 pairs at level 3;
- JPEG alone at quality 90/70/50/30/20/10/5;
- SIDD Small (320 patches, labelled by ISO band), as before.

**Protocols.** *cal seen*: the query's own pair or quality is among the references, on other
photographs (the condition was anticipated at calibration time). *cal unseen*: it is excluded.
Singles never see their own level; SIDD Small is disjoint from SIDD validation.

**Journal scope** (`TIP=1 python cover_ood.py run`): singles, mixtures, JPEG alone at quality
20/10/5 (the conference Appendix O cells, 900) and SIDD validation; pool 37, fixed `S_SCUNet_real`.
Noise + JPEG and Poisson + read are dropped as queries and as references.

| query | oracle | D13 bank | D13 cal seen / unseen | dscon bank | dscon cal seen | dscon cal unseen |
|---|---|---|---|---|---|---|
| singles (unseen level) | 3.31 | +2.15 | +1.59 / +1.59 | +2.41 | +2.22 [+2.02, +2.39] | +2.22 |
| mixtures | 1.57 | -0.12 | +0.99 / +0.44 | +0.62 | +1.17 [+1.05, +1.27] | +0.85 [+0.72, +0.96] |
| JPEG q20/10/5 | 0.76 | -1.89 | +0.07 / -0.06 | -1.53 | +0.38 [+0.20, +0.56] | +0.26 [+0.06, +0.47] |
| SIDD validation | 5.05 | -10.43 | +4.67 / +4.67 | -7.87 | +3.32 [+2.12, +4.52] | +3.32 |

Sources: `cover_ood_tip.csv`; the earlier pool-37 calibration run with all suites is
`cover_ood_37cal.csv`. JPEG by quality: `jpeg_by_quality_tip.csv`.

### 4.7 dscon + γ, routed with 5-NN (adopted 2 December 2026)

**γ** is an 8th coordinate: the exponent of the noise-level function, var(noise) ∝ intensity^γ.
It is the weighted slope of log robust variance (MAD²) of the finest Haar diagonal detail against
log intensity, in 10 bins on [4, 251], on the flatter half of the 2×2 block positions; bins with
fewer than 50 samples or within one robust sd of 0 or 255 are dropped, and fewer than 3 usable bins
give 0. Typical values: 0 additive, about 0.85 Poisson, about 1.7 speckle, about 0 correlated and
anisotropic, median -0.79 on SIDD (sRGB), and 0 on 79% of JPEG cells. Without it, Poisson and
speckle read as Gaussian noise of the same level.

**5-NN.** Each label maps to its mean PSNR vector over the 37 candidates; a query averages these
vectors over its 5 nearest references and takes the argmax (k = 1 is the conference router). On the
bank the k curve is flat from k = 3 to 20 (`knn_k_curve_bank.csv`).

`descriptor/dscon_gamma.py` gives `descriptor(img) -> 8 values` and `route(...)`; it is frozen with
`dscon_gamma_freeze.json` (dscon.py, stats_lib.py and d13_final.py keep their 30 November hashes).
Run with `TIP=1 EXTRA=gamma KNN=5 python cover_ood.py run`.

| descriptor, router | singles | mixtures seen / unseen | JPEG seen / unseen | SIDD |
|---|---|---|---|---|
| dscon, 1-NN | +2.22 | +1.17 / +0.85 | +0.38 / +0.26 | +3.32 |
| dscon, 5-NN | +2.40 | +1.17 / +0.89 | +0.33 / +0.16 | +3.87 |
| dscon + γ, 1-NN | +2.41 | +1.21 / +0.74 | +0.40 / +0.31 | +4.28 |
| **dscon + γ, 5-NN** | **+2.61 [+2.45, +2.76]** | **+1.21 [+1.09, +1.31] / +0.86 [+0.73, +0.96]** | **+0.37 [+0.19, +0.55] / +0.24 [+0.04, +0.45]** | **+4.56 [+3.70, +5.48]** |

Oracles: 3.31, 1.57, 0.76, 5.05. Calibration references, pool 37. Paired difference against dscon
1-NN: singles +0.39 [+0.31, +0.47], mixtures +0.04 [+0.01, +0.06] seen and +0.01 [-0.03, +0.05]
unseen, JPEG n.s., SIDD +1.25 [+0.67, +1.95]. Bank alone, dscon + γ 5-NN: singles +2.68, mixtures
+0.50, JPEG -1.52, SIDD -8.28. Sources: `cover_ood_tip_extra.csv` (1-NN, also dscon + nlf),
`cover_ood_tip_k5_extra.csv` (5-NN), `jpeg_by_quality_tip_k5_extra.csv`, `mix_by_family_bank.csv`,
`mix_pairs_bank_*.csv`, `mix_tail_bank.csv`; PCA loadings `pca_dscon.csv`, `pca_dscon_gamma.csv`;
figures in `mixtures_v1/results/figures/`.

### 4.8 Journal figures (pool 36, dscon + γ, 5-NN; 2 December 2026)

`mixtures_v1/fig_tip.py` draws three figures in the style of the conference figures
(`lib/style.py`) into `mixtures_v1/results/figures/paper/` (PDF, PNG in `png/`), with the numbers
behind them as `results/fig{2,3,4}_tip*.csv`.

- **Fig. 2, the descriptor space.** 105 conditions (60 single-noise, 45 mixtures), the 5 nearest
  neighbours from the other nine domains, as the router. (a) The router's choice is the best
  candidate of the query's condition for 87% of images (singles 87%, mixtures 87%), against 54%
  when the conditions' PSNR vectors are permuted among conditions; the neighbours' plurality
  condition is the query's for 58%. With one neighbour: 88%, 63% and 57% (`fig2_knn.py`,
  `fig2_tip_agreement_knn.csv`). (b) PCA, PC1 against PC3 (mostly γ). (c)
  Substitution loss against centroid distance: Spearman ρ = 0.55 over 9,380 ordered pairs whose
  best candidates differ.
- **Fig. 3, routing against output selectors, on the mixtures.** NIQE −1.48, CLIP-IQA+ −0.21,
  MC-SURE −4.76 dB, against routing +0.50 (single-noise references only), +1.21 (+ calibration
  references of all 45 pairs) and +1.25 (+ those of the query's own pair). Oracle 1.57. Per
  stratum: impulse, banding or anisotropic, other. Only these three selectors were scored on the
  mixtures; none on the parametric benchmark.
- **Fig. 4.** (a) Parametric splits with k-NN routing (`param_knn.py`, gated: k = 1 reproduces
  D13 and dscon exactly): S1 +2.79 [+2.61, +2.96], S2 +2.26 [+2.07, +2.41], S3 +2.17
  [+2.01, +2.33]; oracle 3.42, 2.96, 3.67. (b) Mixtures, the three reference variants. (c) The
  45 pairs as a 10 × 10 family matrix: above the diagonal with the references of the same pair,
  below with single-noise references only.

**Own pair only** (`mix_own_pair.py`, gated cell by cell against `cover_ood.py`): adding only the
query's own pair to the bank gives +1.25 [+1.14, +1.35] on the mixtures, against +1.21 with all 45
pairs (difference +0.04 [+0.03, +0.06]) and +0.86 with the other 44 pairs only
(`mix_own_pair.csv`, per pair `mix_own_pair_pairs.csv`).

## 5. Files

| path | what |
|---|---|
| `descriptor/dscon.py`, `stats_lib.py`, `dscon_freeze.json` | the frozen descriptor and its hashes |
| `descriptor/dscon_gamma.py`, `dscon_gamma_freeze.json` | dscon + γ and the 5-NN router (the adopted journal descriptor) |
| `descriptor/example_dscon.py` | dscon on the demo photograph under four noises (runs from this repository) |
| `mixtures_v1/mixture_design.py`, `protocol.json`, `manifest.csv`, `gate_cells.json` | mixture design as code, frozen parameters and per-cell fingerprints |
| `mixtures_v1/score_mixtures.py`, `mixtures.sbatch`, `parametric_frozen.py` | GPU scoring of the 36 candidates with the gate |
| `mixtures_v1/descriptors.py`, `libstats.py`, `build_contrasts.py` | D13 and dscon on the bank and the mixtures |
| `mixtures_v1/route_mixtures.py`, `covering_mixtures.py`, `prudent_rules.py` | mixture routing, covering, prudent rule |
| `mixtures_v1/decision_search.py` | the search that picked the seven coordinates |
| `mixtures_v1/param_desc.py` | parametric S1-S3/E3 with a swapped descriptor |
| `mixtures_v1/ood_eval.py`, `cover_ood.py` | OOD suites and the covered bank |
| `mixtures_v1/fbcnn_all.py`, `fbcnn.sbatch` | FBCNN on every cell set, with model and input gates |
| `mixtures_v1/calibration.py`, `cal.sbatch`, `calibration/` | calibration references on the bank photographs, with their protocols |
| `mixtures_v1/jpeg_by_quality.py` | JPEG q20/10/5 by quality |
| `mixtures_v1/knn_bank.py`, `mix_by_family.py` | the k curve on the bank; mixtures by family, per pair and loss tails |
| `mixtures_v1/pca_dscon.py`, `slides_figs.py` | PCA of the descriptor space and the figures in `OUTLINE.md` |
| `mixtures_v1/fig_tip.py`, `fig2_knn.py`, `param_knn.py`, `mix_own_pair.py` | journal Figs. 2-4, parametric splits with k-NN, mixtures with the own pair's references |
| `mixtures_v1/results/` | summary CSVs for every table above, and `figures/` (journal figures in `figures/paper/`) |

**Running the code.**
- `example_dscon.py` runs from this repository.
- The other scripts are the research scripts as they were run. They read the experiment tree
  through `NF_ROOT` and `ZOO_ROOT`: the parametric generator (`rewrite/`), the ImageNette
  photographs, the specialist weights and the per-cell score files. That tree is not in this
  repository, and neither are the clean crops, per-cell CSVs or `.npz` descriptor files (too
  large).
- The sbatch files expect the environment variables they name.
