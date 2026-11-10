#!/bin/bash
# Score the v2 specialists and the twelve General-purpose / Hybrid network candidates on the
# clean-JPEG cells (tools/jpeg_clean.py). The script first checks that this machine rebuilds the
# locally generated cells exactly and that the networks reproduce the frozen tensors, and stops if
# either fails. Resumable per domain. Submit from the bundle root, in an environment with torch and
# deepinv, with your own account and the inputs this repository does not ship:
#
#     IMAGENETTE=<ImageNette root> SPECIALISTS=<folder of M_<condition>_v2.pt> \
#     ZOO_SRC_EXTRA=<folder of complementary_toolbox.py> COMPLEMENTARY_CACHE=<its weight cache> \
#     TORCH_HOME=<...> HF_HOME=<...> sbatch --account=<account> experiments/jpeg_clean/run.sbatch
#
# then, on any machine with the new tensors:
#
#     python tools/jpeg_clean.py analyze
#
#SBATCH --job-name=jpeg_clean
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --output=experiments/jpeg_clean/out/%x_%j.out
#SBATCH --error=experiments/jpeg_clean/out/%x_%j.err
set -euo pipefail
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
: "${IMAGENETTE:?set IMAGENETTE to the ImageNette root}"
: "${SPECIALISTS:?set SPECIALISTS to the folder holding the v2 specialist checkpoints}"
: "${ZOO_SRC_EXTRA:?set ZOO_SRC_EXTRA to the folder holding complementary_toolbox.py}"
: "${COMPLEMENTARY_CACHE:?set COMPLEMENTARY_CACHE to the complementary toolbox weight cache}"
: "${TORCH_HOME:?set TORCH_HOME to the cache holding the public checkpoints}"
: "${HF_HOME:?set HF_HOME to the Hugging Face cache}"
export ZOO_SRC_EXTRA COMPLEMENTARY_CACHE TORCH_HOME HF_HOME
nvidia-smi || true
python tools/jpeg_clean.py score --imagenette "$IMAGENETTE" --specialists "$SPECIALISTS" --device cuda
