#!/bin/bash
# Score the General-purpose and Hybrid candidates on the JPEG and Poisson-Gaussian cells
# (tools/general_new_conditions.py). One GPU per job; SUITES picks jpeg, pg or both, so the two
# suites can run as two jobs. The script runs two gates first (the cluster rebuilds the locally
# generated cells exactly; the candidates reproduce the frozen Hybrid tensor) and stops if either
# fails. It is resumable per (suite, domain). Submit from the bundle root, in an environment with
# torch and deepinv, with your own account and the inputs this repository does not ship:
#
#     IMAGENETTE=<ImageNette root> ZOO_SRC_EXTRA=<folder of complementary_toolbox.py> \
#     COMPLEMENTARY_CACHE=<its weight cache> TORCH_HOME=<...> HF_HOME=<...> SUITES=jpeg \
#         sbatch --account=<account> experiments/general_new_conditions/run.sbatch
#
# then, on any machine with the new tensors:
#
#     python tools/general_new_conditions.py analyze
#
#SBATCH --job-name=gen_newcond
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --output=experiments/general_new_conditions/out/%x_%j.out
#SBATCH --error=experiments/general_new_conditions/out/%x_%j.err
set -euo pipefail
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
: "${IMAGENETTE:?set IMAGENETTE to the ImageNette root}"
: "${ZOO_SRC_EXTRA:?set ZOO_SRC_EXTRA to the folder holding complementary_toolbox.py}"
: "${COMPLEMENTARY_CACHE:?set COMPLEMENTARY_CACHE to the complementary toolbox weight cache}"
: "${TORCH_HOME:?set TORCH_HOME to the cache holding the public checkpoints}"
: "${HF_HOME:?set HF_HOME to the Hugging Face cache}"
export ZOO_SRC_EXTRA COMPLEMENTARY_CACHE TORCH_HOME HF_HOME
nvidia-smi || true
python tools/general_new_conditions.py score --imagenette "$IMAGENETTE" --suites "${SUITES:-jpeg,pg}" --device cuda
