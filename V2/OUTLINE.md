# New outline: the journal version (IEEE TIP)

Working document for the TIP version of *Blind Denoiser Selection Without Noise Identification*.
Target: submission by Christmas 2026. Last update: 2 December 2026.

**How to use this file.** It holds the story, the numbers and the plan of the paper in one place.
Edit it directly. Mark open items with your initials, tick the boxes when done, and write
`> [MC] ...` comments under any paragraph you disagree with. Every number below has a CSV in
`mixtures_v1/results/`, named next to the table.

---

## 1. The story in one paragraph

A test image arrives with unknown noise. Many denoisers exist and each is best on some noise, so
the problem is to pick one. We do it **without naming the noise**. Eight statistics measure what
the noise does: how much it is correlated, at which scale and in which direction, how strong it
is, whether it has impulses or clipping, and how its variance grows with intensity (γ). A query is
placed in this space next to labelled **calibration references**, and their best denoiser is
applied. Labels exist only on the references, never on the query. One bank of references and one
pool of denoisers serve single noises, mixtures of two noises, JPEG and real camera noise (SIDD).
A new condition is covered by adding references (SIDD) or a denoiser (JPEG), with no retraining.

## 2. What changed since the conference paper

| | Conference | Journal |
|---|---|---|
| Descriptor | D13, 13 statistics | dscon + γ, 8 statistics, each with a physical meaning |
| Router | 1-NN | 5-NN: mean of the label PSNR vectors of the 5 nearest references |
| Pool | Union-36 | Union-36 + FBCNN = 37 |
| References | the parametric bank | one bank: singles + calibration mixtures + JPEG + SIDD Small |
| Mixtures | 14 pixel-mask mixtures (discrete benchmark) | superposition, all 45 pairs of the 10 families, 13,500 cells |
| Real noise | SIDD, bank only (−10.4 dB) | SIDD with SIDD Small references (+4.56 dB, 90% of the oracle) |
| JPEG | Appendix O, not routed | FBCNN as 37th candidate, JPEG references labelled by quality |

## 3. The descriptor: dscon + γ

Every coordinate except the level reads 0 on white noise of any strength. Each channel is
despiked (3×3 median for impulses), split into orthonormal Haar bands, and measured with MAD² on a
flat-scene mask. Code: `descriptor/dscon_gamma.py` (frozen 2 Dec 2026, hashes in
`dscon_gamma_freeze.json`); the first seven coordinates are `descriptor/dscon.py`, unchanged since
30 Nov.

| # | coordinate | what it reads |
|---|---|---|
| 1 | `corr_amount` | how much spatially correlated noise there is (coarse bands over the finest diagonal) |
| 2 | `corr_scale` | > 0 low-pass correlation, < 0 band-pass at scale 2 (annular) |
| 3 | `corr_orient` | signed orientation, fine and coarse (banding, anisotropic) |
| 4 | `fine_hv` | excess of horizontal and vertical detail over diagonal at level 1 |
| 5 | `marg_var` | noise strength |
| 6 | `imp_frac` | fraction of impulse pixels |
| 7 | `clip_frac` | fraction of saturated pixels |
| 8 | **`γ`** | exponent of the noise-level function: var(noise) ∝ intensity^γ |

**γ, the missing coordinate.** With the first seven alone, Poisson and speckle read as Gaussian
noise of the same level: the nearest reference of a Poisson cell was another Poisson cell only 39%
of the time, speckle 56%. γ is the slope of log robust variance against log intensity:
- residual: the finest Haar diagonal detail, which cancels constant and linear intensity;
- only the flatter half of the 2×2 block positions is used;
- MAD² in 10 log-intensity bins on [4, 251]; bins with fewer than 50 samples or within one robust
  sd of 0 or 255 are dropped; weighted slope; fewer than 3 bins gives 0.

| noise | typical γ |
|---|---|
| additive (Gaussian, Laplacian, uniform) | 0 |
| Poisson | ≈ 0.85 |
| speckle | ≈ 1.7 |
| correlated, anisotropic | ≈ 0 (not inflated by structure) |
| SIDD, sRGB | median −0.79 (after the camera pipeline) |
| JPEG | falls back to 0 on 79% of cells (no diagonal detail in flat zones) |

**Figure: the space.** PCA on the standardised bank of 18,000 single-noise cells; JPEG and SIDD
projected. PC1–PC3 explain 45, 16 and 14% of the variance. PC1 runs from the level to the
correlation statistics (white left, structured right). PC3 is mostly γ (loading 0.74):
signal-dependent noises sit above additive ones.

![dscon alone vs dscon + γ](mixtures_v1/results/figures/before_after.png)
![families in PC1–PC3](mixtures_v1/results/figures/families.png)
![best denoiser per cell in PC1–PC3](mixtures_v1/results/figures/denoisers.png)

Reading of the denoiser figure: additive → pretrained Gaussian models; signal-dependent →
real-noise models (SCUNet real); structured → our specialists; SIDD → real-noise models (98% of
cells); JPEG → FBCNN (97% of cells). Nearby references share the same best denoiser, which is why
nearest-neighbour routing works. Loadings: `mixtures_v1/results/pca_dscon_gamma.csv`.

## 4. The router

- References are standardised with their own mean and sd.
- Each label (a condition: family and level, mixture pair, JPEG quality, SIDD ISO band) maps to the
  vector of mean PSNRs of the 37 candidates over that label's references.
- A query averages these vectors over its 5 nearest references and takes the argmax.
- k = 1 is the conference router. The k curve on the bank is flat from k = 3 to 20
  (`knn_k_curve_bank.csv`, figure below); k = 5 is not a tuned value.
- Out-of-support flag (Ledoit–Wolf density, 99th percentile of the bank, fallback to fixed): with
  calibration references it fires on ≤ 5% of queries and changes nothing material.

![k curve on the bank](mixtures_v1/results/figures/knn_k_curve_bank.png)

## 5. Benchmarks and protocol

- **Pool of 37:** 11 classical filters, 14 specialists (M_), 8 pretrained Gaussian, 3 pretrained
  real-noise (SCUNet real, Restormer real, NAFNet SIDD), FBCNN.
- **Fixed baseline:** S_SCUNet_real, the best single candidate on the references, in every fold.
- **Parametric (singles):** 10 families × 6 levels = 60 conditions; 10 ImageNette domains × 30
  photos = 18,000 cells. A query never sees its own domain or its own level.
- **Mixtures:** `y = clip(x + n_A(x) + n_B(x))`, the same generators as the parametric suite,
  impulse applied last, both components at level 3; 45 pairs on photos 1–30 = 13,500 cells.
- **JPEG:** quality 20/10/5 as in the conference Appendix O, 900 cells.
- **SIDD:** 1,280 validation blocks, scene-cluster bootstrap.
- **Calibration references,** built once on the bank photos 31–60, never tested:
  45 mixture pairs at level 3; JPEG at quality 90/70/50/30/20/10/5; SIDD Small (320 patches by ISO
  band, disjoint from the validation blocks).
- **Two protocols:** *seen* = the query's own pair or quality is among the references (on other
  photos): the condition was anticipated at calibration. *Unseen* = it is excluded.
- **Intervals:** 95% paired bootstrap over domains and photos (5,000 draws).

## 6. Results

### 6.1 Headline: dscon + γ, 5-NN, calibration references, pool 37

Gain over fixed SCUNet real, dB. Source: `cover_ood_tip_k5_extra.csv`.

| query | oracle | seen | unseen | % of oracle (seen) |
|---|---|---|---|---|
| singles (unseen level) | 3.31 | +2.61 [2.45, 2.76] | same | 79% |
| mixtures | 1.57 | +1.21 [1.09, 1.31] | +0.86 [0.73, 0.96] | 77% (unseen 55%) |
| JPEG q20/10/5 | 0.76 | +0.37 [0.19, 0.55] | +0.24 [0.04, 0.45] | 48% |
| SIDD validation | 5.05 | +4.56 [3.70, 5.48] | same | 90% |

Every interval is above zero. Singles and SIDD have no "seen" variant (the own level is always
excluded; SIDD Small is disjoint from validation).

### 6.2 Ablations (same references and protocol)

| descriptor, router | singles | mixtures seen / unseen | JPEG seen / unseen | SIDD |
|---|---|---|---|---|
| D13 (conference), 1-NN | +1.59 | +0.99 / +0.44 | +0.07 / −0.06 | +4.67 |
| dscon, 1-NN | +2.22 | +1.17 / +0.85 | +0.38 / +0.26 | +3.32 |
| dscon, 5-NN | +2.40 | +1.17 / +0.89 | +0.33 / +0.16 | +3.87 |
| dscon + γ, 1-NN | +2.41 | +1.21 / +0.74 | +0.40 / +0.31 | +4.28 |
| **dscon + γ, 5-NN** | **+2.61** | **+1.21 / +0.86** | **+0.37 / +0.24** | **+4.56** |

Paired difference, dscon + γ 5-NN minus dscon 1-NN: singles +0.39 [0.31, 0.47]; mixtures +0.04
[0.01, 0.06] seen, +0.01 [−0.03, 0.05] unseen; JPEG −0.01 / −0.02 (n.s.); SIDD +1.25 [0.67, 1.95].
Share of cells losing more than 1 dB: singles 9.1% → 3.8%; mixtures 2.7% → 1.6% (seen), 8.8% →
7.7% (unseen); SIDD 10.5% → 3.0%. γ also closes the SIDD gap to D13 (+4.56 vs +4.67).
Sources: `cover_ood_tip.csv` (D13, dscon 1-NN), `cover_ood_tip_extra.csv` (1-NN),
`cover_ood_tip_k5_extra.csv` (5-NN).

### 6.3 What the references buy: bank alone vs calibration references

| query | oracle | bank alone | + calibration references (seen) |
|---|---|---|---|
| singles | 3.31 | +2.68 | +2.61 |
| mixtures | 1.57 | +0.50 | +1.21 |
| JPEG q20/10/5 | 0.76 | −1.52 | +0.37 |
| SIDD | 5.05 | −8.28 | +4.56 |

The bank alone cannot reach FBCNN (no parametric label maps to it) and has nothing near SIDD.

### 6.4 Mixtures by family (bank alone)

Mean over the 9 pairs containing each family; `mix_by_family_bank.csv`, figure below. With the
bank alone, γ helps the pairs with Poisson (+0.30) and speckle (+0.12) and costs on white +
structured pairs (Gaussian −0.44, correlated −0.45): dscon used to send those to the Poisson/speckle
labels (SCUNet real) by confusion, which happened to be right. With calibration references the
difference disappears (+0.04 seen, +0.01 unseen). Per pair: `mix_pairs_bank_*.csv`; loss tails:
`mix_tail_bank.csv`.

![mixtures by family](mixtures_v1/results/figures/mix_by_family_bank.png)

### 6.5 JPEG by quality

`jpeg_by_quality_tip_k5_extra.csv` (dscon + γ, 5-NN).

| quality | oracle | always FBCNN | router seen | router unseen | FBCNN chosen (seen) |
|---|---|---|---|---|---|
| q20 | 0.38 | +0.37 | −0.26 | −0.42 | 65% |
| q10 | 0.58 | +0.57 | +0.19 | +0.09 | 78% |
| q5 | 1.33 | +1.33 | +1.17 | +1.06 | 91% |
| all | 0.76 | +0.76 | +0.37 | +0.24 | 78% |

FBCNN is the best candidate on 97% of JPEG cells, so "always FBCNN" equals the oracle; the router
gets there only through descriptor neighbours. At q20 mild JPEG looks like weak Gaussian or
correlated noise and each non-FBCNN pick costs more than the FBCNN picks earn. With the pool of 36
alone the JPEG oracle headroom is only 0.27 dB. FBCNN is chosen on 0.3% of single-noise cells and
never on mixtures or SIDD, so pool 37 equals pool 36 outside JPEG.

**Framing:** JPEG is a demonstration of extensibility (add one denoiser and its references, and
the router uses it on 78% of cells), not a win over "always FBCNN".

### 6.6 SIDD

From −8.28 dB with the bank alone to +4.56 with 320 SIDD Small references, 90% of the oracle.
γ is negative on real sRGB noise (median −0.79), which separates SIDD from every synthetic
family; it adds +1.25 dB over dscon 1-NN. Real-noise models are chosen on 98% of cells.

## 7. Paper outline

1. **Introduction.** Many denoisers, unknown noise; pick one without identifying it. Contributions:
   1. a training-free router over a frozen pool of 37 denoisers, driven by eight interpretable
      noise statistics;
   2. calibration references: a new noise kind means adding references, a new denoiser means
      adding a candidate, no retraining;
   3. one bank evaluated on parametric noise, 45 mixtures, JPEG and real noise (SIDD);
   4. an out-of-support flag with a safe fallback.
2. **Related work.** Blind denoising and noise estimation, including noise-level-function
   estimation (background for γ). All-in-one restoration (PromptIR, MoCE-IR, AdaptIR): complementary,
   such a model can join the pool. Model selection and no-reference quality as selectors (NIQE,
   CLIP-IQA+, SURE).
3. **Problem setting.** Pool, oracle, fixed baseline chosen on the references, gain over fixed,
   regret. At test time only the image is known.
4. **Method.** 4.1 the eight statistics (one paragraph each, γ last); 4.2 calibration references
   and labels; 4.3 the 5-NN router; 4.4 the out-of-support flag.
5. **Benchmarks and protocol.** Section 5 above.
6. **Results.** 6.1 headline table; 6.2 parametric in the conference protocol (S1/S2/S3,
   `param_desc.csv`, to be redone with γ 5-NN); 6.3 mixtures with per-family view and loss tails;
   6.4 JPEG and SIDD (extending by references and by a denoiser); 6.5 baselines (section 8 below);
   6.6 ablations (descriptor, k, flag, bank size).
7. **Analysis.** The PC1–PC3 figures: geometry of the noise space and of the best denoisers. Where
   routing fails: unseen white + structured mixtures, mild JPEG.
8. **Limitations.** A new noise kind needs references; JPEG relies on adding FBCNN; the
   statistics are physically motivated with these families in view (validated on unseen levels,
   mixtures, photos and real noise); unseen mixtures reach 55% of the oracle.
9. **Conclusion.**

Appendices: the statistics in full; per-condition tables; JPEG by quality; k curve; loss tails;
pool list; compute cost.

## 8. What reviewers will ask, and the plan

**Strengths to lean on.** One message (measure the noise, don't name it); interpretable
statistics, γ as a classical physical quantity; clean mixture design with seen/unseen protocols;
SIDD at 90% of the oracle.

**Risks.**
1. *Baselines.* Today we compare only with the fixed denoiser and the oracle.
2. *JPEG as a win does not hold:* "always FBCNN" already equals the oracle and q20 still loses.
   Frame it as extensibility (section 6.5).
3. *Hand-designed statistics, designed knowing the 10 families.* Defences: the physical meaning of
   each one, the held-out domains, and SIDD, where no statistic was designed for real noise. A
   second real dataset would close it.
4. *Unseen mixtures at 55% of the oracle:* state it as a limitation.

**To do** (add initials to claim an item):
- [ ] Learned router on the same calibration references (MLP or gradient boosting on the 8
      statistics, same folds). CPU, existing cells.
- [ ] All-in-one models on the TIP setup: MoCE-IR as fixed baseline and as a 38th candidate (the
      conference numbers are in `../csv/moceir_column.csv`); PromptIR as a competitor; AdaptIR at
      least in the discussion.
- [ ] SIDD sanity baseline: "real image → NAFNet SIDD" (the router has no such label, but a
      reviewer will propose it).
- [ ] Second real-noise dataset (PolyU, Nam or DND) with its own references.
- [ ] Parametric S1/S2/S3 table redone with dscon + γ, 5-NN.
- [ ] No-reference selectors (NIQE, CLIP-IQA+, SURE) on the TIP query sets.
- [ ] Rewrite sections 3–7 of the paper around this structure.

**Decisions taken.**
- 1 Dec 2026: journal scope = singles, mixtures, JPEG q20/10/5, SIDD; pool 37; noise + JPEG and
  Poisson + read dropped.
- 2 Dec 2026: descriptor = dscon + γ, router = 5-NN; dscon 1-NN and D13 stay as ablations.

## 9. Reproducing the numbers

The research scripts read the experiment tree through `NF_ROOT` and `ZOO_ROOT` (see
`README.md`, section 5); the CSVs are in `mixtures_v1/results/`.

    TIP=1 python cover_ood.py run                          # D13 and dscon, 1-NN -> cover_ood_tip.csv
    TIP=1 EXTRA=gamma,nlf python cover_ood.py run          # + an 8th coordinate -> cover_ood_tip_extra.csv
    TIP=1 EXTRA=gamma KNN=5 python cover_ood.py run        # headline -> cover_ood_tip_k5_extra.csv
    CELLS=cover_ood_tip_k5_extra python jpeg_by_quality.py # JPEG by quality
    python knn_bank.py; python mix_by_family.py            # k curve, mixtures by family
    TIP=1 python slides_figs.py                            # the three PCA figures

The descriptor alone runs from the repository root:

    python -c "import sys; sys.path[:0]=['V2/descriptor','lib']; import dscon_gamma as G; print(G.NAMES)"
