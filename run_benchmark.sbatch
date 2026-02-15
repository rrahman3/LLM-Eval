#!/bin/bash
#SBATCH --job-name=qwen_benchmark
#SBATCH --partition=GPU
#SBATCH --gres=gpu:H200:2
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --output=logs/qwen_benchmark_%j.out
#SBATCH --error=logs/qwen_benchmark_%j.err

# Print job information
echo "=================================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Node: $SLURM_NODELIST"
echo "Start Time: $(date)"
echo "=================================================="
echo ""

# Create logs directory if it doesn't exist
mkdir -p logs

# Activate virtual environment (if using one)
# source venv/bin/activate

# Print GPU information
echo "📊 GPU Information:"
nvidia-smi
echo ""

# Set environment variables
export CUDA_VISIBLE_DEVICES=0,1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

echo "=================================================="
echo "🚀 Starting Qwen Benchmark with vLLM"
echo "=================================================="
echo ""

# Run the benchmark script
python benchmark.py

EXIT_CODE=$?

echo ""
echo "=================================================="
echo "Job completed with exit code: $EXIT_CODE"
echo "End Time: $(date)"
echo "=================================================="

exit $EXIT_CODE
