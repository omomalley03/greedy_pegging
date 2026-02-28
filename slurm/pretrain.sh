#!/bin/bash
#SBATCH -J crib-pretrain
#SBATCH -A MLMI-omo26-SL2-GPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --mail-type=NONE
#SBATCH -p ampere

. /etc/profile.d/modules.sh
module purge
module load rhel8/default-amp

CONDA_BASE=/rds/project/rds-xyBFuSj0hm0/MLMI2.M2025/miniconda3
source "$CONDA_BASE/bin/activate" cribbage

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

echo "JobID: $SLURM_JOB_ID"
echo "Time: $(date)"
echo "Node: $(hostname)"
echo "Directory: $(pwd)"
echo ""

python -u pretrain_discard.py \
    --dataset-path discard_dataset.npz \
    --save-path pretrained_discard.pt \
    --epochs 30 \
    --batch-size 256 \
    --lr 1e-3 \
    2>&1 | tee logs/pretrain.$SLURM_JOB_ID.log
