# Technical Diagnostics & Troubleshooting Addendum

## Issue #001: Python 3.13 + Triton Compilation Failure - Diagnostic Guide

### Quick Diagnosis Flowchart

```
Job fails? 
├─ Is error about torch._inductor.exc.InductorError?
│  ├─ YES → See "Inductor Errors" section
│  └─ NO → Check other error patterns below
│
├─ Does error mention "cuda_utils.c" or "CalledProcessError"?
│  ├─ YES → Triton compilation failure (likely Section 1)
│  └─ NO → Different issue
│
├─ Does error mention "triton.runtime.driver" or "CudaUtils"?
│  ├─ YES → CUDA header missing in compilation (Section 2)
│  └─ NO → Different layer
│
└─ Does log show "Initializing a V1 LLM engine" + compilation error?
   ├─ YES → vLLM V1 engine issue (Section 3)
   └─ NO → Something else
```

---

## Diagnostic Sections

### 1. Torch Inductor Compilation Error

**Symptom Log Snippet:**
```
torch._inductor.exc.InductorError: CalledProcessError: Command '['/usr/bin/gcc', 
'/tmp/.../cuda_utils.c', '-O3', '-shared', '-fPIC', ...'] returned non-zero exit status 1.
```

**Root Cause:** gcc is trying to compile Triton's CUDA utilities but fails

**Diagnostic Steps:**
```bash
# Check if torch.compile is running
grep -n "torch.compile\|torch._dynamo\|torch._inductor" logs/*.out

# Check compilation env vars
echo "TORCH_COMPILE_DISABLE=$TORCH_COMPILE_DISABLE"
echo "TRITON_BACKEND=$TRITON_BACKEND"
echo "VLLM_TORCH_COMPILE_LEVEL=$VLLM_TORCH_COMPILE_LEVEL"

# Check if torch.compile is actually disabled in code
grep -A 5 "TORCH_COMPILE_DISABLE" main.py
```

**Fix Applied:**
```python
# TOP of main.py (before import torch)
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TRITON_BACKEND"] = "POLYGLOT"
os.environ["VLLM_DISABLE_CUSTOM_OPS"] = "1"

import torch
torch._dynamo.config.suppress_errors = True
torch.compiler.reset()
```

---

### 2. Triton CUDA Header Missing

**Symptom Log Snippet:**
```
triton/backends/nvidia/driver.py", line 63, in __init__
    mod = compile_module_from_src(
        src=Path(os.path.join(dirname, "driver.c")).read_text(),
...
subprocess.check_call(cc_cmd, stdout=subprocess.DEVNULL)
...
CalledProcessError: Command '['/usr/bin/gcc', '...', '-I.../cuda.h', ...]' 
returned non-zero exit status 1.
```

**Root Cause:** Triton trying to compile a C program that #includes cuda.h, but CUDA dev headers not found

**Diagnostic Steps:**
```bash
# Check if CUDA headers are available
find /usr -name "cuda.h" 2>/dev/null
find /apps -name "cuda.h" 2>/dev/null
find /opt -name "cuda.h" 2>/dev/null

# Check CUDA_HOME
echo "CUDA_HOME=${CUDA_HOME}"
ls -la ${CUDA_HOME}/include/cuda.h 2>/dev/null

# Check what Triton is trying to use
python -c "from triton.backends.nvidia.driver import Driver; print(Driver.__file__)"

# Check gcc include paths
gcc -print-search-dirs | grep programs
```

**Fix Applied:**
Use `TRITON_BACKEND=POLYGLOT` to avoid native CUDA compilation entirely

**Alternative Fix (requires admin):**
```bash
# Install CUDA development package (requires sudo)
sudo yum install cuda-toolkit-12.8-devel
# or
module load cuda-devel/12.8
```

---

### 3. vLLM V1 Engine Loading Despite VLLM_USE_V1=0

**Symptom Log Snippet:**
```
INFO ... Initializing a V1 LLM engine (v0.15.1)
... (then torch.compile errors)
```

**Root Cause:** Environment variable set in sbatch (after Python starts) but vLLM imports in main.py start before env vars are exported

**Timeline:**
```
1. sbatch script starts
2. Exports VLLM_USE_V1=0 (line 52)
3. Calls: python main.py
4. Python process starts
5. Python imports modules (vLLM config reads env vars - may use defaults)
6. VLLM_USE_V1=0 now effective, but too late for initialization
```

**Diagnostic Steps:**
```bash
# Show where env vars are set in sbatch
grep -n "export VLLM" run_main.sbatch

# Show where vllm import happens in main.py
grep -n "from vllm import\|import vllm" main.py

# Confirm env var was actually set when Python started
python -c "import os; print('VLLM_USE_V1:', os.environ.get('VLLM_USE_V1'))"
```

**Expected Output (After Fix):**
```
(EngineCore_DP0 pid=...) INFO ... Initializing a V0 LLM engine (v0.15.1)
```

**Fix Applied:**
```python
# main.py BEFORE "import vllm"
os.environ["VLLM_USE_V1"] = "0"
os.environ["VLLM_TORCH_COMPILE_LEVEL"] = "0"
```

---

### 4. enforce_eager=True Not Working

**Symptom Log Snippet:**
```
INFO ... Enforce eager set, overriding optimization level to -O0
(Worker_TP1) ERROR ... torch._dynamo.eval_frame.compile_wrapper()
...
```

**Root Cause:** `enforce_eager=True` parameter only disables compilation **for the main forward pass**, not for **nested decorated functions** in custom ops

**Code Path:**
```
LLM forward pass (eager=True ✓)
  → Qwen2 model forward
    → vocab_parallel_embedding.forward_native()
      → get_masked_input_and_mask() [DECORATED with @torch.compile] ✗
```

**Fix Applied:**
Use `VLLM_DISABLE_CUSTOM_OPS=1` to bypass decorated custom ops entirely

---

## Error Pattern Matching Table

| Error Type | Key Log Phrases | Root Cause | Fix |
|---|---|---|---|
| Inductor | `torch._inductor.exc.InductorError`, `CalledProcessError` | torch.compile triggered | Disable before imports |
| Triton CUDA | `triton.runtime.driver`, `CudaUtils`, `cuda.h` | No CUDA dev headers | TRITON_BACKEND=POLYGLOT |
| V1 Loading | `Initializing a V1 LLM engine`, then compile error | Env vars too late | Set in Python before imports |
| enforce_eager Fail | `Enforce eager set`, then compile error | Nested decorated ops | VLLM_DISABLE_CUSTOM_OPS=1 |
| V1 Auto-Enable | `V1 LLM engine` without VLLM_USE_V1 set | vLLM default behavior | Explicitly set VLLM_USE_V1=0 |

---

## Log Analysis Commands

### Commands to Run on Failed Job Logs

```bash
# 1. Check for compilation errors
grep -i "torch._inductor\|triton\|cuda.h\|not found" logs/*.out | head -20

# 2. Check what engine loaded
grep -i "initializing.*engine" logs/*.out

# 3. Check environment variables
grep -i "non-default args\|enforce_eager\|optimization level" logs/*.out

# 4. Get full error stack
grep -n "Traceback\|ERROR\|File \"" logs/*.out | head -30

# 5. Check gcc command that failed (extract compile command)
grep -B 5 "CalledProcessError" logs/*.out | grep "\['/usr/bin/gcc"

# 6. Monitor GPU memory (shows where it fails)
grep -i "Memory\|GPU\|CUDA" logs/*.out | head -20

# 7. Find exact function that triggered compilation
grep -B 10 "compile_wrapper\|dynamo" logs/*.out | tail -15
```

### Recommended Log Analysis Script

```bash
#!/bin/bash
# analyze_error.sh - Automated error analysis
LOG_FILE=${1:-logs/qwen_inference_*.out}

echo "=== ERROR ANALYSIS ==="
echo "1. Main Error:"
grep -i "ERROR\|Error\|error:" "$LOG_FILE" | head -1

echo -e "\n2. Error Type:"
if grep -q "torch._inductor" "$LOG_FILE"; then
    echo "   Type: PyTorch Inductor Error"
elif grep -q "triton" "$LOG_FILE"; then
    echo "   Type: Triton Compilation Error"
elif grep -q "V1 LLM engine" "$LOG_FILE"; then
    echo "   Type: vLLM V1 Engine Issue"
fi

echo -e "\n3. Environment Variables:"
grep "VLLM\|TORCH_COMPILE\|TRITON" "$LOG_FILE" | grep -i "^INFO.*args\|export"

echo -e "\n4. Function Stack (Last 5 before error):"
grep "File \"" "$LOG_FILE" | tail -5
```

---

## Verification Commands

### Verify Fix is Working

```bash
# 1. Check Python environment startup
python -c "import sys; print('Python:', sys.version); import torch; print('torch.compile compiled:', hasattr(torch, 'compile'))"

# 2. Verify env vars are set correctly
for var in TORCH_COMPILE_DISABLE VLLM_USE_V1 VLLM_TORCH_COMPILE_LEVEL VLLM_DISABLE_CUSTOM_OPS; do
    echo "$var=${!var}"
done

# 3. Test torch._dynamo is suppressing errors
python -c "import torch; print('suppress_errors:', torch._dynamo.config.suppress_errors)"

# 4. Check vLLM version and available engines
python -c "import vllm; print(vllm.__version__); from vllm import LLM; help(LLM.__init__)" | grep -i "enforce_eager\|compilation"

# 5. Verify model loads without compilation
python -c "
import os
os.environ['TORCH_COMPILE_DISABLE'] = '1'
os.environ['VLLM_DISABLE_CUSTOM_OPS'] = '1'
from vllm import LLM
llm = LLM('Qwen/Qwen2-7B-Instruct', tensor_parallel_size=2, enforce_eager=True)
print('✓ Model loaded without compilation errors')
"
```

---

## Preventing Similar Issues

### Checklist for Future torch.compile + CUDA Environments

- [ ] Test with multiple Python versions (3.9, 3.11, 3.13)
- [ ] Test with multiple PyTorch versions (2.0, 2.1, 2.9+)
- [ ] Set `TORCH_COMPILE_DISABLE=1` BEFORE Python imports if targeting compatibility
- [ ] Test on cluster node with no CUDA dev headers installed
- [ ] Document compilation requirements explicitly
- [ ] Use eager mode for production stability, compiled mode only for performance experiments
- [ ] Monitor for new vLLM versions changing default engine (V0 to V1)
- [ ] Test inference startup (20-30 seconds) before running long-running jobs

### Required Environment Variables for Production

```bash
# MUST be set before "python main.py"
export TORCH_COMPILE_DISABLE=1
export TRITON_BACKEND=POLYGLOT
export VLLM_USE_V1=0
export VLLM_TORCH_COMPILE_LEVEL=0
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export VLLM_DISABLE_CUSTOM_OPS=1
```

---

## References

- PyTorch torch.compile: https://pytorch.org/docs/stable/generated/torch.compile.html
- Triton Compiler: https://triton-lang.org/
- vLLM Documentation: https://docs.vllm.ai/
- vLLM Issues Template: https://github.com/vllm-project/vllm/issues

---

**Last Updated:** 2026-02-14  
**Created For:** Issue #001 Resolution  
**Difficulty Level:** Advanced (requires understanding of multiple compilation layers)
