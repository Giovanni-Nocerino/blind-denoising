#!/bin/bash
# Score MoCE-IR (AIO-3, heavy) on the frozen, JPEG and Poisson-Gaussian cells
# (tools/moceir_column.py). The script first checks that the model reproduces the authors' CBSD68
# numbers and that this machine rebuilds the cells exactly, and stops if either fails. Resumable
# per (suite, domain). Submit from the bundle root, in an environment with torch and einops, with
# your own account and the inputs this repository does not ship:
#
#     MOCEIR_SRC=<MoCE-IR repository>/src MOCEIR_WEIGHTS=<state_dict .pt> IMAGENETTE=<root> \
#     CBSD68=<folder of the 68 png> sbatch --account=<account> experiments/moceir/run.sbatch
#
# then, on any machine with the new tensors:
#
#     python tools/moceir_column.py analyze
#
#SBATCH --job-name=moceir
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --output=experiments/moceir/out/%x_%j.out
#SBATCH --error=experiments/moceir/out/%x_%j.err
set -euo pipefail
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
: "${MOCEIR_SRC:?set MOCEIR_SRC to the src/ folder of the MoCE-IR repository}"
: "${MOCEIR_WEIGHTS:?set MOCEIR_WEIGHTS to the MoCE-IR AIO-3 state_dict}"
: "${IMAGENETTE:?set IMAGENETTE to the ImageNette root}"
: "${CBSD68:?set CBSD68 to the folder holding the 68 CBSD68 png files}"
export MOCEIR_SRC
nvidia-smi || true
python tools/moceir_column.py score --weights "$MOCEIR_WEIGHTS" --imagenette "$IMAGENETTE" \
    --cbsd68 "$CBSD68" --suites "${SUITES:-frozen,jpeg,pg}" --device cuda
