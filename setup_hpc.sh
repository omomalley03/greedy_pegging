#!/bin/bash
# One-time setup on HPC login node.
# Usage: bash setup_hpc.sh
#
# Creates a conda environment named 'cribbage' with torch and numpy.

set -e

module purge
module load rhel8/default-amp

CONDA_BASE=/rds/project/rds-xyBFuSj0hm0/MLMI2.M2025/miniconda3
source "$CONDA_BASE/bin/activate"

echo "Creating 'cribbage' conda environment..."
conda create -n cribbage python=3.11 -y
conda activate cribbage
pip install torch numpy

echo ""
echo "Setup complete. Activate with:"
echo "  source $CONDA_BASE/bin/activate cribbage"
