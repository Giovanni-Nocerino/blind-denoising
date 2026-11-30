#!/bin/bash
#SBATCH --job-name=fbcnn
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err

# FBCNN (37th candidate) on every cell set that lacks it: fbcnn_all.py. Submit from <NF_ROOT>/mixtures_v1/:
#   sbatch --account=$USER fbcnn.sbatch
# Gates first (model reproduces the stored FBCNN PSNR; every regenerated cell matches its local
# fingerprint); resumable per set.

set -uo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR}"
export NF_ROOT="${NF_ROOT:-$(cd .. && pwd)}"
export ZOO_ROOT="${ZOO_ROOT:-${NF_ROOT}/zerotrain_zoo}"
export FBCNN_REPO="${FBCNN_REPO:?set FBCNN_REPO (clone of the FBCNN repository with model_zoo/fbcnn_color.pth)}"
export SIDD_DIR="${SIDD_DIR:?set SIDD_DIR (SIDD validation sRGB blocks)}"
activate() { set +u; conda activate "$1"; set -u; }
module load miniconda3
eval "$(conda shell.bash hook)"
activate noisefp-gpu
mkdir -p out err results/fbcnn
nvidia-smi || true
for p in fbcnn_inputs.npz m_jpeg_fbcnn_scores.npz sidd_small_patches.npz "${FBCNN_REPO}/model_zoo/fbcnn_color.pth" \
         "${SIDD_DIR}/ValidationNoisyBlocksSrgb.mat" "${SIDD_DIR}/ValidationGtBlocksSrgb.mat" manifest.csv; do
  [[ -e "$p" ]] || { echo "MISSING: $p"; exit 2; }
done
python fbcnn_all.py score --require-cuda ${FBCNN_SETS:+--sets ${FBCNN_SETS}}
