#!/bin/bash
#SBATCH -p <your-partition>
#SBATCH --job-name=unetpkg_synth
#SBATCH --gres=gpu:1
#SBATCH --gpu-bind=single:0
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

set -euo pipefail

# Site-specific: load your Python/conda module and activate an environment with the requirements installed.
module load <your-python-module>
eval "$(conda shell.bash hook)"
conda activate <your-env>

cd "$SLURM_SUBMIT_DIR"

CONFIG_PATH="${1:-UNet/library/config.json}"
python UNet/library/train_UNet.py --config "${CONFIG_PATH}"
