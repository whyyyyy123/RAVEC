#!/usr/bin/env bash
#SBATCH --job-name=ravec-collect
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=ravec-collect-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project root}"
source scripts/env.sh
python -m ravec.cli collect --config "${RUNTIME_CONFIG:-configs/runtime.json}" \
  --tasks "${TASKS:?}" --seed "${COLLECTION_SEED:-0}" --output "${RUN_OUTPUT:-runs/collection}"
