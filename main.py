import os
from typing import List, Optional
import time

# CRITICAL: Disable torch.compile and Triton compilation BEFORE imports
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TRITON_BACKEND"] = "POLYGLOT"  # Use polyglot instead of CUDA to avoid native compilation
os.environ["VLLM_USE_V1"] = "0"
os.environ["VLLM_TORCH_COMPILE_LEVEL"] = "0"
os.environ["VLLM_ATTENTION_BACKEND"] = "FLASH_ATTN"
os.environ["VLLM_DISABLE_CUSTOM_OPS"] = "1"  # Disable custom ops that require compilation

import torch
from vllm import LLM, SamplingParams

# Ensure torch.compile is completely disabled
torch._dynamo.config.suppress_errors = True
torch.compiler.reset()

class MultiGPUQwenInference:
    """
    Multi-GPU LLM Inference class for Qwen models using vLLM.
    Uses vLLM's tensor parallelism for efficient multi-GPU inference.
    """
    
    def __init__(
        self,
        model_name: str = "Qwen/Qwen2-7B-Instruct",
        tensor_parallel_size: Optional[int] = None,
        gpu_memory_utilization: float = 0.7,
        trust_remote_code: bool = True,
        dtype: str = "half"
    ):
        """
        Initialize the multi-GPU inference engine with vLLM.
        
        Args:
            model_name: HuggingFace model identifier
            tensor_parallel_size: Number of GPUs for tensor parallelism (None = auto-detect)
            gpu_memory_utilization: Fraction of GPU memory to use (0.0-1.0)
            trust_remote_code: Whether to trust remote code for model
            dtype: Model dtype ("half", "float16", "bfloat16", "float32")
        """
        print(f"🚀 Initializing vLLM Multi-GPU Qwen Inference")
        
        # Auto-detect GPU count
        num_gpus = torch.cuda.device_count()
        print(f"📊 Available GPUs: {num_gpus}")
        
        for i in range(num_gpus):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
            mem_gb = torch.cuda.get_device_properties(i).total_memory / 1e9
            print(f"    Memory: {mem_gb:.2f} GB")
        
        # Set tensor parallel size
        if tensor_parallel_size is None:
            tensor_parallel_size = num_gpus
        
        print(f"\n⚙️  Configuration:")
        print(f"  Model: {model_name}")
        print(f"  Tensor Parallel Size: {tensor_parallel_size}")
        print(f"  GPU Memory Utilization: {gpu_memory_utilization}")
        print(f"  Dtype: {dtype}")
        
        # Initialize vLLM
        print(f"\n📥 Loading model with vLLM (V0 Engine - Stable)...")
        self.llm = LLM(
            model=model_name,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            trust_remote_code=trust_remote_code,
            dtype=dtype,
            max_model_len=None,
            enforce_eager=True  # Disable torch.compile to avoid Python 3.13 issues
        )
        
        print(f"✅ Model loaded successfully with vLLM")
        print(f"🎯 Using PagedAttention for efficient KV cache management")
        print(f"🚀 Tensor parallelism across {tensor_parallel_size} GPU(s)")
    
    def generate(
        self,
        prompts: List[str],
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = -1,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        stop: Optional[List[str]] = None
    ) -> List[str]:
        """
        Generate text completions for given prompts using vLLM.
        
        Args:
            prompts: List of input prompts
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0.0 = greedy)
            top_p: Nucleus sampling parameter
            top_k: Top-k sampling parameter (-1 = disabled)
            frequency_penalty: Frequency penalty (0.0 = disabled)
            presence_penalty: Presence penalty (0.0 = disabled)
            stop: List of stop strings
        
        Returns:
            List of generated texts
        """
        # Create sampling parameters
        sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_tokens=max_tokens,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            stop=stop
        )
        
        print(f"\n🔄 Generating {len(prompts)} completion(s)...")
        start_time = time.time()
        
        # Generate completions
        outputs = self.llm.generate(prompts, sampling_params)
        
        generation_time = time.time() - start_time
        
        # Extract generated texts
        generated_texts = [output.outputs[0].text for output in outputs]
        
        # Calculate statistics
        total_tokens = sum(len(output.outputs[0].token_ids) for output in outputs)
        throughput = total_tokens / generation_time
        
        print(f"⚡ Generated {total_tokens} tokens in {generation_time:.2f}s")
        print(f"📊 Throughput: {throughput:.2f} tokens/s")
        print(f"⏱️  Average time per request: {generation_time/len(prompts):.2f}s")
        
        return generated_texts
    
    def chat(
        self,
        messages: List[dict],
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9
    ) -> str:
        """
        Chat interface using Qwen's chat template.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
        
        Returns:
            Generated response
        """
        # Format chat messages into a single prompt
        # Qwen format: <|im_start|>role\ncontent<|im_end|>
        prompt = ""
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            prompt += f"<|im_start|>{role}\n{content}<|im_end|>\n"
        
        # Add assistant prompt
        prompt += "<|im_start|>assistant\n"
        
        # Generate response
        outputs = self.generate(
            [prompt],
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=["<|im_end|>"]
        )
        
        return outputs[0].strip()


def main():
    """Main function demonstrating multi-GPU inference with Qwen using vLLM."""
    
    # Initialize inference engine with vLLM
    # Note: tensor_parallel_size will auto-detect available GPUs
    inference = MultiGPUQwenInference(
        model_name="Qwen/Qwen2-7B-Instruct",  # Change to your preferred model
        tensor_parallel_size=None,  # None = use all available GPUs
        # enable_chunked_prefill=False,
        gpu_memory_utilization=0.9,
        dtype="half"  # Use float16 for efficiency
    )
    
    print("\n" + "="*80)
    print("💬 Chat Mode Example")
    print("="*80)
    
    # Example 1: Chat mode
    messages = [
        {"role": "system", "content": "You are a helpful AI assistant."},
        {"role": "user", "content": "Explain quantum computing in simple terms."}
    ]
    
    print("\n📝 User Message:")
    print(messages[-1]["content"])
    print("\n🤖 Assistant Response:")
    response = inference.chat(messages, max_tokens=256)
    print(response)
    
    print("\n" + "="*80)
    print("📊 Batch Inference Example")
    print("="*80)
    
    # Example 2: Batch text generation (vLLM handles batching efficiently)
    prompts = [
        "Write a haiku about artificial intelligence:",
        "List three benefits of renewable energy:",
        "Explain the theory of relativity in one sentence:",
        "What is the capital of France?",
        "Describe machine learning in 20 words:"
    ]
    
    outputs = inference.generate(
        prompts,
        max_tokens=128,
        temperature=0.8
    )
    
    for prompt, output in zip(prompts, outputs):
        print(f"\n📝 Prompt: {prompt}")
        print(f"🤖 Output: {output}")
        print("-" * 80)
    
    print("\n" + "="*80)
    print("🎯 Advanced Sampling Example")
    print("="*80)
    
    # Example 3: Advanced sampling parameters
    creative_prompts = ["Write a creative story about a robot learning to paint:"]
    
    print("\n🎨 Creative Generation (high temperature):")
    creative_outputs = inference.generate(
        creative_prompts,
        max_tokens=200,
        temperature=1.2,  # Higher temperature for creativity
        top_p=0.95,
        frequency_penalty=0.5  # Reduce repetition
    )
    print(creative_outputs[0])


if __name__ == "__main__":
    main()