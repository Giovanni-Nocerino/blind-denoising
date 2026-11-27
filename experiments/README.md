# The stages that produced the frozen tensors

These scripts are included as a record of how the tensors under `raw/` were produced. They are
not part of the analysis path and do not run from this bundle: they need a GPU, the denoiser
checkpoints, the photograph sets, and the full artifact tree of the original repository, none of
which are redistributed here. Their paths therefore still refer to that repository's layout
(`zerotrain_zoo/`, `rewrite/src`, an `artifacts/` tree) rather than to this bundle's `src/`.

    discrete/         the descriptor extraction over the 10x40x30 benchmark, its integrity gate
                      against the cached X13, the ablation, and the condition-mask self-test
    generator/        the corruption transforms used to build the benchmark
    library_scaling/  how the gain moves as the calibration library grows
    liu/              the faithful reimplementation of the comparison method, and its arms
    reference_free/   the no-reference selectors (NIQE, BRISQUE, TOPIQ, MUSIQ, CLIP-IQA+, ARNIQA)
                      and MC-SURE, scored on the same held-out conditions
    sensitivity/      the parameter-sensitivity sweep and the descriptor cost measurement
    sidd/             the SIDD validation and hybrid-pool evaluations
    specialists/      training of the specialist networks and the analysis of the resulting pool

The analysis in `lib/` and `tools/` never calls any of this: it reads the frozen tensors and
recomputes every descriptor and statistic itself. That separation is the point of the two rules
in the top-level README.
