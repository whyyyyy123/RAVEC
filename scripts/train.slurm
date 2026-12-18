#!/usr/bin/env bash
#SBATCH --job-name=ravec-controller
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=ravec-train-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project root}"
source scripts/env.sh
python -m ravec.cli train --train "${TRAIN_BANK:?}" --calibration "${CALIBRATION_BANK:?}" \
  --validation "${VALIDATION_BANK:?}" --config configs/train.json \
  --seed "${FIT_SEED:-0}" --output "${RUN_OUTPUT:-runs/controller}"
