# Multi-GPU LLM Inference with Qwen using vLLM

High-performance multi-GPU inference for Qwen language models using vLLM's tensor parallelism and PagedAttention.

## Features

- 🚀 **vLLM Engine**: Industry-leading inference performance with PagedAttention
- ⚡ **Tensor Parallelism**: Efficient model sharding across multiple GPUs
- 💬 **Chat Interface**: Built-in chat mode with Qwen's chat template
- 📊 **Continuous Batching**: Automatic batching for maximum throughput
- 🎯 **Flexible Sampling**: Temperature, top-p, top-k, frequency/presence penalties
- 📈 **Performance Metrics**: Real-time throughput tracking (tokens/second)

## Why vLLM?

vLLM provides significant advantages over standard transformers:
- **3-10x faster** inference through PagedAttention
- **Better memory efficiency** with KV cache optimization
- **Higher throughput** with continuous batching
- **Production-ready** with robust error handling

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### Basic Usage

```bash
python main.py
```

### Custom Model Selection

Edit `main.py` and change the model name:

```python
inference = MultiGPUQwenInference(
    model_name="Qwen/Qwen2-7B-Instruct",
    tensor_parallel_size=2,  # Number of GPUs (None = auto-detect all)
    gpu_memory_utilization=0.9,
    dtype="half"  # float16 for efficiency
)
```

Available Qwen models:
- `Qwen/Qwen2-7B-Instruct` (7B parameters)
- `Qwen/Qwen2-72B-Instruct` (72B parameters)
- `Qwen/Qwen1.5-14B-Chat` (14B parameters)

## Usage Examples

### Chat Mode

```python
from main import MultiGPUQwenInference

inference = MultiGPUQwenInference(tensor_parallel_size=2)

messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is machine learning?"}
]

response = inference.chat(messages, max_tokens=256)
print(response)
```

### Batch Generation

```python
prompts = [
    "Explain quantum computing:",
    "What is artificial intelligence?",
    "How does a neural network work?"
]

# vLLM automatically handles batching efficiently
outputs = inference.generate(
    prompts,
    max_tokens=128,
    temperature=0.7
)
```

## Configuration Options

### Tensor Parallelism

Control how the model is distributed across GPUs:

```python
inference = MultiGPUQwenInference(
    model_name="Qwen/Qwen2-7B-Instruct",
    tensor_parallel_size=2,  # Use 2 GPUs
    gpu_memory_utilization=0.9  # Use 90% of GPU memory
)
```

### Generation Parameters

- `max_tokens`: Maximum tokens to generate (default: 512)
- `temperature`: Sampling temperature (default: 0.7, range: 0.0-2.0)
  - 0.0 = greedy decoding (deterministic)
  - Higher = more creative/random
- `top_p`: Nucleus sampling threshold (default: 0.9, range: 0.0-1.0)
- `top_k`: Top-k sampling (-1 = disabled)
- `frequency_penalty`: Penalize frequent tokens (0.0-2.0)
- `presence_penalty`: Penalize repeated tokens (0.0-2.0)
- `stop`: List of stop strings to end generation

Example with advanced parameters:
```python
outputs = inference.generate(
    prompts,
    max_tokens=256,
    temperature=0.8,
    top_p=0.95,
    top_k=50,
    frequency_penalty=0.5,  # Reduce repetition
    presence_penalty=0.3
)
```

## Performance Tips

1. **Tensor Parallelism**: Set `tensor_parallel_size` to number of GPUs for best performance
2. **GPU Memory**: Increase `gpu_memory_utilization` (0.9-0.95) for better throughput
3. **Batch Size**: vLLM handles batching automatically - just send multiple prompts
4. **dtype**: Use "half" (float16) or "bfloat16" for faster inference
5. **PagedAttention**: Automatically enabled - handles KV cache efficiently

## GPU Requirements

### Memory Requirements (with FP16):
- **Qwen2-7B**: ~14GB VRAM (can run on 1x H100/H200/A100)
- **Qwen2-14B**: ~28GB VRAM (1x H100/H200 or 2x smaller GPUs)
- **Qwen2-72B**: ~140GB VRAM (requires multiple high-memory GPUs)

### Recommended Tensor Parallelism:
- **2x H200 (280GB total)**: Can run Qwen2-72B efficiently
- **4x A100 (320GB total)**: Optimal for Qwen2-72B
- **8x GPUs**: For largest models or highest throughput

## Troubleshooting

### Out of Memory Error
- Reduce `gpu_memory_utilization` (try 0.85 or 0.8)
- Use smaller model variant
- Increase `tensor_parallel_size` to distribute across more GPUs
- Ensure dtype is "half" (float16) not "float32"

### Slow Inference
- Verify proper GPU utilization with `nvidia-smi`
- Ensure `tensor_parallel_size` matches available GPUs
- Check network bandwidth between GPUs for multi-GPU setups
- Send multiple prompts together (vLLM optimizes batching)

### vLLM Installation Issues
```bash
# Install with CUDA 12.1
pip install vllm

# Or for specific CUDA version
pip install vllm --extra-index-url https://download.pytorch.org/whl/cu121
```

## Benchmarks (Expected Performance)

On 2x H200 GPUs with Qwen2-7B:
- **Throughput**: ~2000-3000 tokens/second
- **Latency**: <100ms for first token
- **Batch Size**: Efficiently handles 10+ concurrent requests

## License

MIT
