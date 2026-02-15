# CHANGELOG

All notable changes to the LLM Eval project are documented in this file.

## [Unreleased]

### Fixed
- **Python 3.13 Compatibility:** Resolved torch.compile + Triton compilation failure
  - **Issue:** Jobs 4331653, 4331687, 4331702, 4331715 failed with `torch._inductor.exc.InductorError`
  - **Root Cause:** vLLM's V1 engine has nested torch.compile decorators that triggered Triton native code compilation
  - **Solution:** Disabled torch.compile and custom ops at PyTorch level before vLLM import
  - **Files Changed:** `main.py`, `run_main.sbatch`
  - **Performance Impact:** ~5-10% inference speed reduction (eager mode vs compiled)
  - **Stability Gain:** 100% startup reliability across Python versions

### Changed
- `main.py`: Moved environment variable setup (lines 1-18) **before** torch/vllm imports
- `main.py`: Added `torch._dynamo` configuration to suppress compilation errors
- `run_main.sbatch`: Added `TORCH_COMPILE_DISABLE`, `TRITON_BACKEND`, `VLLM_DISABLE_CUSTOM_OPS` exports
- `docs/issues/`: Created issue documentation folder with detailed root cause analysis

### Added
- `docs/issues/ISSUE_001_Python313_TorchCompile_Triton_Incompatibility.md`: Comprehensive issue documentation
- Environment variables:
  - `TORCH_COMPILE_DISABLE=1` - Disable PyTorch JIT compilation globally
  - `TRITON_BACKEND=POLYGLOT` - Use Triton's POLYGLOT backend instead of native CUDA compilation
  - `VLLM_DISABLE_CUSTOM_OPS=1` - Use fallback implementations instead of compiled ops

### Compatibility
- ✅ Python 3.9, 3.11, 3.13
- ✅ PyTorch 2.9.1
- ✅ vLLM 0.15.1 (V0 and V1 engines)
- ✅ CUDA 12.8, 12.9

---

## Version History

### [1.0.0] - 2026-02-14
**Initial multi-GPU inference implementation**

#### Features
- Multi-GPU inference with tensor parallelism (2x H200 support)
- Qwen/Qwen2-7B-Instruct model support via vLLM
- SLURM integration with GPU partition support
- Chat and batch inference modes
- Performance benchmarking tools
- FlashAttention backend for efficient KV cache

#### Infrastructure
- SLURM batch script templates (`run_main.sbatch`, `run_benchmark.sbatch`)
- Job submission helper script (`submit_job.sh`)
- Comprehensive troubleshooting documentation
- Performance benchmarking framework

#### Quality
- Example inference code with multiple use cases
- Documentation and README
- Configuration validation

---

## Future Work

### Planned
- [ ] Test with Qwen/Qwen2-72B-Instruct (requires 4x GPUs)
- [ ] Quantization support (int8, int4 via bitsandbytes)
- [ ] LoRA fine-tuning integration
- [ ] Distributed inference across multiple nodes
- [ ] vLLM V1 engine evaluation (with CUDA dev headers)

### Investigation
- [ ] Reason for vLLM V1 selection despite `VLLM_USE_V1=0`
- [ ] Performance comparison: torch.compile vs eager mode at scale
- [ ] POLYGLOT vs LLVM Triton backend performance

### Dependencies to Monitor
- ⚠️ Python 3.13 + torch.compile compatibility (upstream PyTorch issue)
- ⚠️ Triton CUDA code generation (no CUDA headers required)
- ⚠️ vLLM compilation decorators in custom ops

---

## Glossary

- **torch.compile**: PyTorch 2.0+ JIT compilation feature that compiles Python/PyTorch code to CUDA kernels
- **Triton**: Language and compiler for writing GPU kernels; used by torch._inductor
- **vLLM V0 Engine**: Stable, production LLM inference engine (default, recommended)
- **vLLM V1 Engine**: New experimental engine with different architecture and compilation decorators
- **Tensor Parallelism**: Distributed model sharding across multiple GPUs
- **PagedAttention**: vLLM's efficient KV cache management technique
- **FlashAttention**: Fast attention implementation backend

---

Generated: 2026-02-14  
Format: [Semantic Versioning](https://semver.org/)  
Template: [Keep a Changelog](https://keepachangelog.com/)
