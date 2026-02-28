#!/bin/bash
#SBATCH -J crib-train
#SBATCH -A MLMI-omo26-SL2-GPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --mail-type=END,FAIL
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

# First run: --load-path pretrained_discard.pt
# To resume an interrupted job: change --load-path to cribbage_dqn.pt
python -u train.py \
    --load-path pretrained_discard.pt \
    --save-path cribbage_dqn.pt \
    --num-games 200000 \
    --train-opponent greedy \
    --discard-lr 0 \
    --pegging-lr 1e-4 \
    --eval-freq 5000 \
    --eval-games 2000 \
    --eval-opponent both \
    2>&1 | tee logs/train.$SLURM_JOB_ID.log
