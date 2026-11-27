#!/bin/bash
# Liu's network retrained on the 14 calibration conditions and read out as an embedding through the
# paper's 1-NN router (tools/liu_embedding.py, POST-FREEZE). Ten leave-one-domain-out folds, about
# two minutes each on one GPU; a fold whose file exists is skipped, so a resubmission resumes.
# The job reuses the App. J crop cache and the Liu package (experiments/liu), which needs a
# NoiseFingerprinting checkout for its generator. Submit from the bundle root, in an environment
# with torch, with your own account and the inputs this repository does not ship:
#
#     NF_ROOT=<NoiseFingerprinting checkout> LIU_CACHE=<folder holding eval_crop.npy> \
#     IMAGENETTE_ROOT=<ImageNette root> LIU_EMBED_WEIGHTS=<scratch for weights> \
#     sbatch --account=<account> experiments/liu_embedding/run.sbatch
#
# then, on any machine with the ten fold files:
#
#     python tools/liu_embedding.py analyze
#
#SBATCH --job-name=liu_embedding
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=experiments/liu_embedding/out/%x_%j.out
#SBATCH --error=experiments/liu_embedding/out/%x_%j.err
set -euo pipefail
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 NPROC=4
: "${NF_ROOT:?set NF_ROOT to a NoiseFingerprinting checkout}"
: "${LIU_CACHE:?set LIU_CACHE to the folder holding eval_crop.npy}"
: "${IMAGENETTE_ROOT:?set IMAGENETTE_ROOT to the ImageNette root}"
: "${LIU_EMBED_WEIGHTS:?set LIU_EMBED_WEIGHTS to a scratch folder}"
export NF_ROOT LIU_CACHE IMAGENETTE_ROOT LIU_EMBED_WEIGHTS
nvidia-smi || true
python tools/liu_embedding.py train
