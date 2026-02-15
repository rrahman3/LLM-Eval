"""
Benchmark script for vLLM multi-GPU inference.
Measures throughput and latency metrics.
"""

import time
import torch
from main import MultiGPUQwenInference
from typing import List


def generate_test_prompts(n: int = 100) -> List[str]:
    """Generate test prompts for benchmarking."""
    prompts = [
        "Explain quantum computing in simple terms.",
        "What are the benefits of renewable energy?",
        "Describe how neural networks work.",
        "What is the theory of relativity?",
        "How does blockchain technology work?",
        "Explain machine learning to a beginner.",
        "What is the difference between AI and ML?",
        "How do transformers work in NLP?",
        "What is the purpose of quantum computers?",
        "Describe deep learning architectures."
    ]
    # Cycle through prompts to reach n
    return [prompts[i % len(prompts)] for i in range(n)]


def benchmark_throughput(
    inference: MultiGPUQwenInference,
    num_prompts: int = 100,
    max_tokens: int = 128
):
    """Benchmark throughput with many prompts."""
    print("\n" + "="*80)
    print(f"📊 Throughput Benchmark ({num_prompts} prompts)")
    print("="*80)
    
    prompts = generate_test_prompts(num_prompts)
    
    print(f"\n⏱️  Starting benchmark...")
    print(f"   Prompts: {num_prompts}")
    print(f"   Max tokens per prompt: {max_tokens}")
    
    start_time = time.time()
    outputs = inference.generate(
        prompts,
        max_tokens=max_tokens,
        temperature=0.7
    )
    total_time = time.time() - start_time
    
    # Calculate metrics
    total_output_tokens = sum(len(output.split()) * 1.3 for output in outputs)  # Rough estimate
    avg_time_per_prompt = total_time / num_prompts
    throughput = total_output_tokens / total_time
    
    print(f"\n📈 Results:")
    print(f"   Total time: {total_time:.2f}s")
    print(f"   Time per prompt: {avg_time_per_prompt:.3f}s")
    print(f"   Estimated throughput: {throughput:.0f} tokens/s")
    print(f"   Prompts per second: {num_prompts/total_time:.2f}")


def benchmark_latency(
    inference: MultiGPUQwenInference,
    num_iterations: int = 10,
    max_tokens: int = 128
):
    """Benchmark single-request latency."""
    print("\n" + "="*80)
    print(f"⚡ Latency Benchmark ({num_iterations} iterations)")
    print("="*80)
    
    prompt = "Explain artificial intelligence in one paragraph."
    latencies = []
    
    print(f"\n⏱️  Measuring latency for single requests...")
    
    for i in range(num_iterations):
        start_time = time.time()
        output = inference.generate(
            [prompt],
            max_tokens=max_tokens,
            temperature=0.7
        )
        latency = time.time() - start_time
        latencies.append(latency)
        print(f"   Run {i+1}/{num_iterations}: {latency:.3f}s")
    
    # Calculate statistics
    avg_latency = sum(latencies) / len(latencies)
    min_latency = min(latencies)
    max_latency = max(latencies)
    
    print(f"\n📈 Results:")
    print(f"   Average latency: {avg_latency:.3f}s")
    print(f"   Min latency: {min_latency:.3f}s")
    print(f"   Max latency: {max_latency:.3f}s")


def benchmark_batch_sizes(
    inference: MultiGPUQwenInference,
    batch_sizes: List[int] = [1, 5, 10, 20, 50],
    max_tokens: int = 128
):
    """Benchmark different effective batch sizes."""
    print("\n" + "="*80)
    print(f"📊 Batch Size Comparison")
    print("="*80)
    
    results = []
    
    for batch_size in batch_sizes:
        prompts = generate_test_prompts(batch_size)
        
        start_time = time.time()
        outputs = inference.generate(
            prompts,
            max_tokens=max_tokens,
            temperature=0.7
        )
        total_time = time.time() - start_time
        
        throughput = (batch_size * max_tokens) / total_time
        avg_latency = total_time / batch_size
        
        results.append({
            'batch_size': batch_size,
            'total_time': total_time,
            'avg_latency': avg_latency,
            'throughput': throughput
        })
        
        print(f"\n   Batch size {batch_size:3d}: "
              f"{total_time:.2f}s total, "
              f"{avg_latency:.3f}s/prompt, "
              f"~{throughput:.0f} tokens/s")
    
    # Find optimal batch size
    best = max(results, key=lambda x: x['throughput'])
    print(f"\n🏆 Best throughput: Batch size {best['batch_size']} "
          f"with ~{best['throughput']:.0f} tokens/s")


def benchmark_gpu_utilization():
    """Display GPU utilization during inference."""
    print("\n" + "="*80)
    print("🖥️  GPU Utilization")
    print("="*80)
    
    num_gpus = torch.cuda.device_count()
    
    print(f"\n📊 Available GPUs: {num_gpus}")
    for i in range(num_gpus):
        props = torch.cuda.get_device_properties(i)
        total_memory = props.total_memory / 1e9
        allocated = torch.cuda.memory_allocated(i) / 1e9
        reserved = torch.cuda.memory_reserved(i) / 1e9
        
        print(f"\n   GPU {i}: {torch.cuda.get_device_name(i)}")
        print(f"      Total memory: {total_memory:.2f} GB")
        print(f"      Allocated: {allocated:.2f} GB ({allocated/total_memory*100:.1f}%)")
        print(f"      Reserved: {reserved:.2f} GB ({reserved/total_memory*100:.1f}%)")


def main():
    """Run all benchmarks."""
    print("\n" + "="*80)
    print("🚀 vLLM Multi-GPU Benchmark Suite")
    print("="*80)
    
    # Display GPU info
    benchmark_gpu_utilization()
    
    # Initialize model
    print("\n📥 Loading model...")
    inference = MultiGPUQwenInference(
        model_name="Qwen/Qwen2-7B-Instruct",
        tensor_parallel_size=None,  # Auto-detect
        gpu_memory_utilization=0.9
    )
    
    # Show GPU utilization after loading
    benchmark_gpu_utilization()
    
    # Run benchmarks
    benchmark_latency(inference, num_iterations=10)
    benchmark_throughput(inference, num_prompts=50)
    benchmark_batch_sizes(inference, batch_sizes=[1, 5, 10, 20, 50])
    
    print("\n" + "="*80)
    print("✅ Benchmark completed!")
    print("="*80)
    print("\n💡 Tips:")
    print("   - Higher batch sizes increase throughput but add latency")
    print("   - vLLM's continuous batching optimizes this automatically")
    print("   - Monitor with: watch -n 1 nvidia-smi")
    print("="*80)


if __name__ == "__main__":
    main()
