"""
Advanced vLLM examples for multi-GPU Qwen inference.
Demonstrates various sampling strategies and use cases.
"""

from main import MultiGPUQwenInference


def example_creative_writing():
    """Example: Creative writing with high temperature."""
    print("\n" + "="*80)
    print("🎨 Creative Writing Example")
    print("="*80)
    
    inference = MultiGPUQwenInference(
        model_name="Qwen/Qwen2-7B-Instruct",
        tensor_parallel_size=None  # Auto-detect GPUs
    )
    
    prompts = [
        "Write a short sci-fi story about AI:",
        "Create a poem about the ocean:",
    ]
    
    outputs = inference.generate(
        prompts,
        max_tokens=300,
        temperature=1.2,  # High creativity
        top_p=0.95,
        frequency_penalty=0.5,  # Reduce repetition
        presence_penalty=0.3
    )
    
    for prompt, output in zip(prompts, outputs):
        print(f"\n📝 {prompt}")
        print(f"✨ {output}\n")


def example_factual_qa():
    """Example: Factual Q&A with low temperature."""
    print("\n" + "="*80)
    print("📚 Factual Q&A Example")
    print("="*80)
    
    inference = MultiGPUQwenInference(
        model_name="Qwen/Qwen2-7B-Instruct"
    )
    
    questions = [
        "What is the speed of light?",
        "Who wrote Romeo and Juliet?",
        "What is the capital of Japan?",
        "When was the internet invented?",
    ]
    
    outputs = inference.generate(
        questions,
        max_tokens=100,
        temperature=0.1,  # Low temperature for factual accuracy
        top_p=0.9
    )
    
    for q, a in zip(questions, outputs):
        print(f"\n❓ {q}")
        print(f"💡 {a}")


def example_code_generation():
    """Example: Code generation."""
    print("\n" + "="*80)
    print("💻 Code Generation Example")
    print("="*80)
    
    inference = MultiGPUQwenInference(
        model_name="Qwen/Qwen2-7B-Instruct"
    )
    
    prompts = [
        "Write a Python function to calculate fibonacci numbers:",
        "Create a JavaScript function to reverse a string:",
    ]
    
    outputs = inference.generate(
        prompts,
        max_tokens=256,
        temperature=0.3,  # Low-medium temperature for code
        top_p=0.95,
        stop=["```\n\n", "```\nNow"]  # Stop at end of code block
    )
    
    for prompt, output in zip(prompts, outputs):
        print(f"\n📝 {prompt}")
        print(f"```\n{output}\n```")


def example_multi_turn_chat():
    """Example: Multi-turn conversation."""
    print("\n" + "="*80)
    print("💬 Multi-Turn Chat Example")
    print("="*80)
    
    inference = MultiGPUQwenInference(
        model_name="Qwen/Qwen2-7B-Instruct"
    )
    
    # Simulate a conversation
    conversation = [
        {"role": "system", "content": "You are a helpful AI assistant."},
        {"role": "user", "content": "What is machine learning?"}
    ]
    
    print("\n🧑 User: What is machine learning?")
    response1 = inference.chat(conversation, max_tokens=200, temperature=0.7)
    print(f"🤖 Assistant: {response1}")
    
    # Continue conversation
    conversation.append({"role": "assistant", "content": response1})
    conversation.append({"role": "user", "content": "Can you give me a simple example?"})
    
    print("\n🧑 User: Can you give me a simple example?")
    response2 = inference.chat(conversation, max_tokens=200, temperature=0.7)
    print(f"🤖 Assistant: {response2}")


def example_parallel_batch_processing():
    """Example: Processing many prompts efficiently."""
    print("\n" + "="*80)
    print("⚡ Parallel Batch Processing Example")
    print("="*80)
    
    inference = MultiGPUQwenInference(
        model_name="Qwen/Qwen2-7B-Instruct"
    )
    
    # Generate many prompts
    prompts = [
        f"Write a one-sentence summary about topic {i}: artificial intelligence, machine learning, deep learning, neural networks, robotics"[i%5]
        for i in range(20)
    ]
    
    print(f"\n🚀 Processing {len(prompts)} prompts with vLLM continuous batching...")
    
    outputs = inference.generate(
        prompts,
        max_tokens=50,
        temperature=0.7
    )
    
    print(f"\n✅ Processed {len(outputs)} completions")
    print("\nFirst 3 outputs:")
    for i in range(3):
        print(f"\n{i+1}. {prompts[i]}")
        print(f"   → {outputs[i]}")


def example_sampling_comparison():
    """Compare different sampling strategies on same prompt."""
    print("\n" + "="*80)
    print("🔬 Sampling Strategy Comparison")
    print("="*80)
    
    inference = MultiGPUQwenInference(
        model_name="Qwen/Qwen2-7B-Instruct"
    )
    
    prompt = "Complete this sentence: The future of AI is"
    
    # Greedy (temperature=0)
    print("\n1️⃣ Greedy Decoding (temperature=0):")
    greedy = inference.generate([prompt], max_tokens=50, temperature=0.0)[0]
    print(f"   {greedy}")
    
    # Low temperature
    print("\n2️⃣ Low Temperature (0.3):")
    low_temp = inference.generate([prompt], max_tokens=50, temperature=0.3)[0]
    print(f"   {low_temp}")
    
    # Medium temperature
    print("\n3️⃣ Medium Temperature (0.7):")
    med_temp = inference.generate([prompt], max_tokens=50, temperature=0.7)[0]
    print(f"   {med_temp}")
    
    # High temperature
    print("\n4️⃣ High Temperature (1.5):")
    high_temp = inference.generate([prompt], max_tokens=50, temperature=1.5)[0]
    print(f"   {high_temp}")


if __name__ == "__main__":
    # Run all examples
    example_factual_qa()
    example_creative_writing()
    example_code_generation()
    example_multi_turn_chat()
    example_parallel_batch_processing()
    example_sampling_comparison()
    
    print("\n" + "="*80)
    print("✅ All examples completed!")
    print("="*80)
