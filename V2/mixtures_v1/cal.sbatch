#!/bin/bash
#SBATCH --job-name=calib
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=23:59:00
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err

# Calibration references on the bank photographs (calibration.py): 36 candidates + FBCNN, PSNR only,
# 17,700 cells in 590 groups. Two jobs, one per half of the domains. Submit from <NF_ROOT>/mixtures_v1/:
#   MIX_DOMAINS=0-4 sbatch --account=$USER cal.sbatch
#   MIX_DOMAINS=5-9 sbatch --account=$USER cal.sbatch
# Quality 20 and 5 (20 groups, ~35 min): CAL_PART=jlow sbatch --account=$USER cal.sbatch
# Gates first (36 candidates on the frozen parametric cells; FBCNN on the stored JPEG-alone PSNR);
# every regenerated cell is checked against its fingerprint; resumable per group.

set -uo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
export TORCH_HOME="${TORCH_HOME:?set TORCH_HOME}"
export HF_HOME="${HF_HOME:?set HF_HOME}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

cd "${SLURM_SUBMIT_DIR}"
export NF_ROOT="${NF_ROOT:-$(cd .. && pwd)}"
export ZOO_ROOT="${ZOO_ROOT:-${NF_ROOT}/zerotrain_zoo}"
# Hybrid members live outside the checkout: two modules in the older zoo tree, three checkpoints in
# the complementary-toolbox cache (same as specialists_v2/night_run.sbatch).
export ZOO_SRC_EXTRA="${ZOO_SRC_EXTRA:?set ZOO_SRC_EXTRA}"
export COMPLEMENTARY_CACHE="${COMPLEMENTARY_CACHE:?set COMPLEMENTARY_CACHE}"
export FBCNN_REPO="${FBCNN_REPO:?set FBCNN_REPO}"
DOMAINS="${MIX_DOMAINS:-0-9}"
export CAL_PART="${CAL_PART:-main}"
SFX=""; [[ "${CAL_PART}" == "main" ]] || SFX="_${CAL_PART}"

activate() { set +u; conda activate "$1"; set -u; }
module load miniconda3
eval "$(conda shell.bash hook)"
activate noisefp-gpu

mkdir -p out err results
nvidia-smi || true
echo "NF_ROOT=${NF_ROOT}  ZOO_ROOT=${ZOO_ROOT}  domains=${DOMAINS}  part=${CAL_PART}"
for p in "${TORCH_HOME}/hub/pyiqa/niqe_modelparameters.mat" "${TORCH_HOME}/hub/clip/RN50.pt" \
         "${NF_ROOT}/specialists_v2/results/weights" "${NF_ROOT}/rewrite/src/noisefp" \
         "${NF_ROOT}/zerotrain_zoo/src" "${ZOO_SRC_EXTRA}/complementary_toolbox.py" \
         "${COMPLEMENTARY_CACHE}" clean_crops.npz manifest.csv gate_cells.json \
         calibration/cal_inputs${SFX}.npz calibration/cal_protocol${SFX}.json fbcnn_inputs.npz m_jpeg_fbcnn_scores.npz \
         "${FBCNN_REPO}/model_zoo/fbcnn_color.pth"; do
  [[ -e "$p" ]] || { echo "MISSING: $p"; exit 2; }
done

echo; echo "=== gate (36 candidates) ==="
python score_mixtures.py gate --require-cuda || { echo "GATE FAILED - nothing scored"; exit 3; }
echo; echo "=== calibration, domains ${DOMAINS} ==="
python calibration.py score --require-cuda --domains "${DOMAINS}"
status=$?
echo "score exit ${status}"
python calibration.py merge || true
exit ${status}
