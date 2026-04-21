#!/bin/bash
#SBATCH -p main
#SBATCH --job-name=unet_local
#SBATCH --gres=gpu:1
#SBATCH --gpu-bind=single:0
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o /home/allanoah/repos/CNT_SEM/logs/%x_%j.out
#SBATCH -e /home/allanoah/repos/CNT_SEM/logs/%x_%j.err

set -euo pipefail

module load anaconda3/2024.02
eval "$(conda shell.bash hook)"
conda activate py_gpu

cd /home/allanoah/repos/CNT_SEM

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
