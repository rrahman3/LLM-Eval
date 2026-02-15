#!/bin/bash
#SBATCH --job-name=qwen_inference
#SBATCH --partition=GPU
#SBATCH --gres=gpu:H200:3
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --output=logs/qwen_inference_%j.out
#SBATCH --error=logs/qwen_inference_%j.err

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
# Uncomment one of the following:
# source venv/bin/activate
# conda activate your_env_name

# Print Python and GPU information
echo "🐍 Python version:"
python --version
echo ""

echo "📊 GPU Information:"
nvidia-smi
echo ""

echo "🔍 PyTorch CUDA availability:"
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda}'); print(f'Number of GPUs: {torch.cuda.device_count()}')"
echo ""

# Set environment variables for optimal performance
export CUDA_VISIBLE_DEVICES=0,1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# CRITICAL: Disable torch.compile, Triton compilation, and custom ops for Python 3.13
export TORCH_COMPILE_DISABLE=1
export TRITON_BACKEND=POLYGLOT
export VLLM_USE_V1=0
export VLLM_TORCH_COMPILE_LEVEL=0
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export VLLM_DISABLE_CUSTOM_OPS=1

# Optional: Set for debugging
# export NCCL_DEBUG=INFO
# export TORCH_DISTRIBUTED_DEBUG=DETAIL

echo "=================================================="
echo "🚀 Starting Qwen Inference with vLLM"
echo "=================================================="
echo ""

# Load any required modules (uncomment and modify as needed)
module load pytorch/2.9.1-cuda12.9

# Run the main script
python main.py

# Capture exit code
EXIT_CODE=$?

echo ""
echo "=================================================="
echo "Job completed with exit code: $EXIT_CODE"
echo "End Time: $(date)"
echo "=================================================="

exit $EXIT_CODE
