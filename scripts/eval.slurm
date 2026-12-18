#!/usr/bin/env bash
#SBATCH --job-name=ravec-evaluate
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=ravec-eval-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project root}"
source scripts/env.sh
python -m ravec.cli evaluate --config "${RUNTIME_CONFIG:-configs/runtime.json}" \
  --tasks "${TASKS:?}" --controller "${CONTROLLER:?}" --replicates "${REPLICATES:-64}" \
  --fit "${FIT_ID:-0}" --price "${PRICE:?Choose on validation questions}" \
  --output "${RUN_OUTPUT:-runs/evaluation}"
