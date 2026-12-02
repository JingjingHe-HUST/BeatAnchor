#!/usr/bin/env bash
set -euo pipefail

export BA_PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$BA_PROJECT"
bash scripts/run.sh prepare
mkdir -p logs
ARGS=(--export=ALL --chdir="$BA_PROJECT" --output="$BA_PROJECT/logs/beatanchor-%j.out")
if [[ -n "${BA_SLURM_PARTITION:-}" ]]; then
  ARGS+=(--partition="$BA_SLURM_PARTITION")
fi
if [[ -n "${BA_SLURM_TIME:-}" ]]; then
  ARGS+=(--time="$BA_SLURM_TIME")
fi
sbatch "${ARGS[@]}" scripts/train.sbatch
