#!/bin/bash
# Score the fourteen v2 specialists on the JPEG and Poisson-Gaussian cells
# (tools/specialists_new_conditions.py). One GPU, one job. The script runs two gates first
# (the cluster rebuilds the locally generated cells exactly; the networks reproduce the frozen
# v2 tensor) and stops if either fails. Submit from the bundle root, with your own account and
# the two input folders, which this repository does not ship:
#
#     WEIGHTS=<folder of M_*_v2.pt> IMAGENETTE=<ImageNette root> \
#         sbatch --account=<account> experiments/specialists_new_conditions/run.sbatch
#
# then, on any machine with the two new tensors:
#
#     python tools/specialists_new_conditions.py analyze
#
#SBATCH --job-name=spec_newcond
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=experiments/specialists_new_conditions/out/%x_%j.out
#SBATCH --error=experiments/specialists_new_conditions/out/%x_%j.err
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
: "${WEIGHTS:?set WEIGHTS to the folder holding M_<condition>_v2.pt}"
: "${IMAGENETTE:?set IMAGENETTE to the ImageNette root}"
nvidia-smi || true
python tools/specialists_new_conditions.py score --weights "$WEIGHTS" --imagenette "$IMAGENETTE" --device cuda
