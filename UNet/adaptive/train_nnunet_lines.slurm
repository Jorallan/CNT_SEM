#!/bin/bash
#SBATCH -p <your-partition>
#SBATCH --job-name=nnunet_lines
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

export nnUNet_compile=False

echo "PWD: $(pwd)"
python - <<'PY'
import torch
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY

python UNet/adaptive/train_nnunet_lines.py \
    --model-mode resenc \
    --resenc-preset XL \
    --trainer nnUNetTrainerDA5
