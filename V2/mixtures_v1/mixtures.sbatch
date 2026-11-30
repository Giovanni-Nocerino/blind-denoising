#!/bin/bash
#SBATCH --job-name=mixtures
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=23:59:00
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err

# Journal mixture benchmark (POST-FREEZE): 36 candidates, NIQE, CLIP-IQA+ and SURE on 13,500 cells.
#
# Two jobs, one per half of the content domains. The stud QOS allows per user 2 running jobs,
# 12 CPUs and 2 GPUs in total (sacctmgr, 29 Nov 2026): 2 x (1 GPU, 6 CPUs) uses all of it.
# The CPUs run the classical operators in parallel, one image per thread. Submit from <NF_ROOT>/mixtures_v1/ (no account line here; give it on the command line):
#
#   mkdir -p out err
#   MIX_DOMAINS=0-4 sbatch --account=$USER mixtures.sbatch
#   MIX_DOMAINS=5-9 sbatch --account=$USER mixtures.sbatch
#
# Each job first runs the gate (ten frozen parametric cells x 36 candidates; minutes) and scores
# nothing if it fails. Scoring is resumable per (pair, domain) group: if a job hits the wall clock,
# resubmit the same command and it continues. When both are done, `python score_mixtures.py report`
# (CPU, seconds) assembles results/mixtures_scores36.npz.

set -uo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
export TORCH_HOME="${TORCH_HOME:?set TORCH_HOME (pyiqa NIQE and CLIP weights)}"
export HF_HOME="${HF_HOME:?set HF_HOME}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

cd "${SLURM_SUBMIT_DIR}"
export NF_ROOT="${NF_ROOT:-$(cd .. && pwd)}"
export ZOO_ROOT="${ZOO_ROOT:-${NF_ROOT}/zerotrain_zoo}"
# Hybrid members live outside the checkout: two modules in the older zoo tree, three checkpoints in
# the complementary-toolbox cache (same as specialists_v2/night_run.sbatch).
export ZOO_SRC_EXTRA="${ZOO_SRC_EXTRA:?set ZOO_SRC_EXTRA}"
export COMPLEMENTARY_CACHE="${COMPLEMENTARY_CACHE:?set COMPLEMENTARY_CACHE}"
DOMAINS="${MIX_DOMAINS:-0-9}"

activate() { set +u; conda activate "$1"; set -u; }
module load miniconda3
eval "$(conda shell.bash hook)"
activate noisefp-gpu

mkdir -p out err results
nvidia-smi || true
echo "NF_ROOT=${NF_ROOT}  ZOO_ROOT=${ZOO_ROOT}  domains=${DOMAINS}"
for p in "${TORCH_HOME}/hub/pyiqa/niqe_modelparameters.mat" "${TORCH_HOME}/hub/clip/RN50.pt" \
         "${NF_ROOT}/specialists_v2/results/weights" "${NF_ROOT}/rewrite/src/noisefp" \
         "${NF_ROOT}/zerotrain_zoo/src" "${ZOO_SRC_EXTRA}/complementary_toolbox.py" \
         "${COMPLEMENTARY_CACHE}" clean_crops.npz manifest.csv gate_cells.json; do
  [[ -e "$p" ]] || { echo "MISSING: $p"; exit 2; }
done

echo; echo "=== gate ==="
python score_mixtures.py gate --require-cuda || { echo "GATE FAILED - nothing scored"; exit 3; }

echo; echo "=== score, domains ${DOMAINS} ==="
python score_mixtures.py score --require-cuda --domains "${DOMAINS}"
status=$?
echo "score exit ${status}"
python score_mixtures.py report || true
exit ${status}
