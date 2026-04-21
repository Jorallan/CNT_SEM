#!/bin/bash
#SBATCH -p main
#SBATCH --job-name=unetpkg_synth
#SBATCH --gres=gpu:1
#SBATCH --gpu-bind=single:0
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o /home/allanoah/repos/CNT_SEM/logs/%x_%j.out
#SBATCH -e /home/allanoah/repos/CNT_SEM/logs/%x_%j.err

set -euo pipefail

module load anaconda3/2024.02
eval "$(conda shell.bash hook)"
conda activate py_gpu

cd /home/allanoah/repos/CNT_SEM

CONFIG_PATH="${1:-UNet/library/config.json}"
python UNet/library/train_UNet.py --config "${CONFIG_PATH}"
