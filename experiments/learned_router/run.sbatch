#!/bin/bash
# The learned-router baseline (tools/learned_router.py): 4 pools x 10 held-out domains = 40
# independent folds. The student QOS allows 2 running jobs and 12 CPUs per user, so this is a
# 2-task array, each task running 20 folds on 6 single-threaded worker processes. Folds that
# already have a part file are skipped, so a resubmission resumes. Submit from the bundle root,
# with the analysis environment active and your own account:
#
#     sbatch --account=<account> experiments/learned_router/run.sbatch
#
# then, once all 40 parts exist under experiments/learned_router/parts/:
#
#     python tools/learned_router.py --combine
#
#SBATCH --job-name=learned_router
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --array=0-1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=experiments/learned_router/out/%x_%A_%a.out
#SBATCH --error=experiments/learned_router/out/%x_%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
lo=$(( SLURM_ARRAY_TASK_ID * 20 )); hi=$(( lo + 19 ))
python tools/learned_router.py --tasks "${lo}-${hi}" --workers "${SLURM_CPUS_PER_TASK}"
