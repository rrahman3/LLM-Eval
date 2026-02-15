#!/bin/bash
# Quick start script for vLLM multi-GPU inference

echo "🚀 vLLM Multi-GPU Setup Script"
echo "================================"

# Check for GPUs
echo ""
echo "📊 Checking GPU availability..."
if ! command -v nvidia-smi &> /dev/null; then
    echo "❌ nvidia-smi not found. Please ensure NVIDIA drivers are installed."
    exit 1
fi

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo ""

# Check Python version
echo "🐍 Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "   Python version: $python_version"

required_version="3.8"
if [ "$(printf '%s\n' "$required_version" "$python_version" | sort -V | head -n1)" != "$required_version" ]; then
    echo "❌ Python 3.8+ required. Current version: $python_version"
    exit 1
fi
echo "   ✅ Python version is compatible"

# Create virtual environment (optional)
echo ""
read -p "📦 Create virtual environment? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    if [ ! -d "venv" ]; then
        echo "   Creating virtual environment..."
        python3 -m venv venv
        echo "   ✅ Virtual environment created"
    fi
    echo "   Activating virtual environment..."
    source venv/bin/activate
    echo "   ✅ Virtual environment activated"
fi

# Install dependencies
echo ""
echo "📥 Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

if [ $? -ne 0 ]; then
    echo "❌ Failed to install dependencies"
    exit 1
fi
echo "✅ Dependencies installed successfully"

# Verify vLLM installation
echo ""
echo "🔍 Verifying vLLM installation..."
python3 -c "import vllm; print(f'   vLLM version: {vllm.__version__}')"

if [ $? -ne 0 ]; then
    echo "❌ vLLM import failed"
    exit 1
fi
echo "✅ vLLM is ready"

# Display usage instructions
echo ""
echo "="*80
echo "✅ Setup Complete!"
echo "="*80
echo ""
echo "📚 Quick Start Guide:"
echo ""
echo "1. Run basic inference:"
echo "   python3 main.py"
echo ""
echo "2. Run advanced examples:"
echo "   python3 advanced_examples.py"
echo ""
echo "3. Run benchmarks:"
echo "   python3 benchmark.py"
echo ""
echo "4. Monitor GPU usage:"
echo "   watch -n 1 nvidia-smi"
echo ""
echo "💡 Tips:"
echo "   - Edit main.py to change model: Qwen/Qwen2-7B-Instruct, Qwen/Qwen2-72B-Instruct, etc."
echo "   - Adjust tensor_parallel_size to use specific number of GPUs"
echo "   - Increase gpu_memory_utilization (0.9-0.95) for better throughput"
echo ""
echo "📖 Documentation: See README.md for detailed usage"
echo "="*80
