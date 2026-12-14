#!/bin/bash
#SBATCH -p <your-partition>
#SBATCH --job-name=unet_local
#SBATCH --gres=gpu:1
#SBATCH --gpu-bind=single:0
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

set -euo pipefail

# Site-specific: load your Python/conda module and activate an environment with the requirements installed.
module load <your-python-module>
eval "$(conda shell.bash hook)"
conda activate <your-env>

cd "$SLURM_SUBMIT_DIR"

# Convenience shorthand:
#   sbatch UNet/local/train_UNet.slurm unet
#   sbatch UNet/local/train_UNet.slurm unetpp
# You can also still pass the normal Python CLI flags directly.
if [[ $# -gt 0 && ( "$1" == "unet" || "$1" == "unetpp" ) ]]; then
  MODEL="$1"
  shift
  python UNet/local/train_UNet.py --model "${MODEL}" "$@"
else
  python UNet/local/train_UNet.py "$@"
fi
