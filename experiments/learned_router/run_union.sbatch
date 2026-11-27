#!/bin/bash
# The learned-router baseline on the merged pool of 36 candidates (tools/learned_router_union.py):
# 10 held-out domains, one fold each, on 10 single-threaded worker processes, then the bootstrap.
# Run it on the cluster, where tools/learned_router.py ran for the other four pools: the Mac's older
# scikit-learn changes some logistic-regression choices. Folds that already have a part file are
# skipped, so a resubmission resumes. Submit from the bundle root, with the analysis environment
# active and your own account:
#
#     sbatch --account=<account> experiments/learned_router/run_union.sbatch
#
#SBATCH --job-name=learned_router_union
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --cpus-per-task=10
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=experiments/learned_router/out/%x_%j.out
#SBATCH --error=experiments/learned_router/out/%x_%j.err
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python tools/learned_router_union.py --folds 0-9 --workers "${SLURM_CPUS_PER_TASK}"
python tools/learned_router_union.py --combine
