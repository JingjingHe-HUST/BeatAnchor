#!/usr/bin/env bash
#SBATCH --job-name=beatanchor
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G

set -euo pipefail
cd "${BA_PROJECT:?Set BA_PROJECT}"
bash scripts/run.sh pretrain
