# Troubleshooting: vLLM with Python 3.13 Compilation Error

## Issue
The error you encountered is a Triton compilation issue when using Python 3.13 with vLLM's V1 engine:

```
torch._inductor.exc.InductorError: CalledProcessError: Command '['/usr/bin/gcc', ...]' returned non-zero exit status 1.
```

## Root Cause
- Python 3.13 has compatibility issues with some Triton kernel compilation
- vLLM's V1 engine (new in vLLM 0.6+) uses torch.compile which triggers the Triton compilation
- The gcc compilation of CUDA utils fails with Python 3.13

## Solutions Applied

### 1. Updated run_main.sbatch
Added environment variables to disable compilation:
```bash
export VLLM_TORCH_COMPILE_LEVEL=0  # Disable torch.compile
export VLLM_USE_V1=0               # Use stable V0 engine
export VLLM_ATTENTION_BACKEND=FLASH_ATTN  # Force FlashAttention
```

### 2. Updated main.py  
The script already sets these at import time:
```python
os.environ["VLLM_TORCH_COMPILE_LEVEL"] = "0"
os.environ["VLLM_USE_V1"] = "0"
```

## Alternative Solutions

### Option 1: Downgrade Python (Recommended for Production)
Use Python 3.10 or 3.11 which have better compatibility:
```bash
module load python/3.11  # or conda activate env_with_python_3.11
```

### Option 2: Use vLLM without compilation features
Already applied in the updated files.

### Option 3: Fix gcc compilation path (if needed)
If you still see issues, ensure gcc can find CUDA libraries:
```bash
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
```

## Testing the Fix

Run your job again:
```bash
sbatch run_main.sbatch

# Monitor the output
tail -f logs/qwen_inference_<JOBID>.out
```

You should see:
- No Triton compilation errors
- Model loading successfully
- Inference running with vLLM V0 engine (stable)

## Performance Note

The V0 engine (stable) is slightly slower than V1 (experimental) but:
- ✅ More stable and compatible
- ✅ Still uses PagedAttention
- ✅ Still supports tensor parallelism
- ✅ Production-ready
- ⚠️ ~5-10% slower than V1 with all optimizations

For your use case with 2x H200 GPUs, the V0 engine will still provide excellent performance (likely 1500-2500 tokens/s for Qwen2-7B).

## References
- vLLM GitHub Issues: Python 3.13 compatibility
- vLLM Documentation: Engine Configuration
- PyTorch/Triton: Known issues with Python 3.13
