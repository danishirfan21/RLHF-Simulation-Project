"""
Quick Demo Script

A lightweight demo to test the RLHF pipeline with minimal resources.
Perfect for testing on CPU or limited hardware.

This creates a tiny dataset, trains a small reward model, and demonstrates
the basic RLHF concepts without requiring extensive compute.
"""
import os
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from config import ProjectPaths


def quick_demo():
    """Run a quick demonstration of the RLHF components"""

    print("\n" + "="*70)
    print("RLHF QUICK DEMO")
    print("="*70 + "\n")

    print("This demo showcases the RLHF pipeline components:\n")
    print("1. Preference data structure")
    print("2. Reward model concept")
    print("3. Model generation comparison\n")

    paths = ProjectPaths()
    paths.create_dirs()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")

    # Step 1: Show preference data structure
    print("-" * 70)
    print("STEP 1: Preference Data Structure")
    print("-" * 70 + "\n")

    sample_preferences = [
        {
            "prompt": "How do I learn Python?",
            "chosen": "Start with the basics: variables, loops, and functions. "
                     "Practice with small projects and use online resources like Python.org.",
            "rejected": "Python is good.",
            "chosen_score": 2.5,
            "rejected_score": 0.8
        },
        {
            "prompt": "What is machine learning?",
            "chosen": "Machine learning is a subset of AI where computers learn from data "
                     "to make predictions or decisions without being explicitly programmed.",
            "rejected": "ML is when computers learn stuff.",
            "chosen_score": 2.8,
            "rejected_score": 0.5
        }
    ]

    print("Sample preference pairs:\n")
    for i, pref in enumerate(sample_preferences, 1):
        print(f"Example {i}:")
        print(f"  Prompt: {pref['prompt']}")
        print(f"  Chosen (score: {pref['chosen_score']}):")
        print(f"    {pref['chosen']}")
        print(f"  Rejected (score: {pref['rejected_score']}):")
        print(f"    {pref['rejected']}")
        print()

    # Save sample data
    demo_data_file = f"{paths.data_dir}/demo_preferences.json"
    with open(demo_data_file, 'w', encoding='utf-8') as f:
        json.dump(sample_preferences, f, indent=2)
    print(f"✓ Saved sample preferences to {demo_data_file}\n")

    # Step 2: Demonstrate model loading
    print("-" * 70)
    print("STEP 2: Model Generation Demo")
    print("-" * 70 + "\n")

    print("Loading GPT-2 (this may take a moment)...\n")
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained("gpt2")
    model.to(device)
    model.eval()

    # Generate with different parameters
    test_prompt = "The future of artificial intelligence is"

    print(f"Prompt: '{test_prompt}'\n")
    print("Generating 3 completions with different temperatures:\n")

    temperatures = [0.3, 0.7, 1.2]

    for i, temp in enumerate(temperatures, 1):
        inputs = tokenizer(test_prompt, return_tensors="pt").to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=50,
                temperature=temp,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )

        completion = tokenizer.decode(outputs[0], skip_special_tokens=True)
        completion = completion[len(test_prompt):].strip()

        print(f"Completion {i} (temp={temp}):")
        print(f"  {completion}\n")

    # Step 3: Explain RLHF process
    print("-" * 70)
    print("STEP 3: RLHF Pipeline Overview")
    print("-" * 70 + "\n")

    print("The complete RLHF pipeline consists of:\n")

    print("1. PREFERENCE DATA GENERATION")
    print("   - Generate multiple completions for each prompt")
    print("   - Rank completions by quality (grammar, helpfulness, etc.)")
    print("   - Create preference pairs (chosen vs rejected)\n")

    print("2. REWARD MODEL TRAINING")
    print("   - Train a model to predict human preferences")
    print("   - Input: (prompt + completion)")
    print("   - Output: scalar reward score")
    print("   - Loss: Ranking loss (chosen should score higher than rejected)\n")

    print("3. PPO FINE-TUNING")
    print("   - Use Proximal Policy Optimization (RL algorithm)")
    print("   - Generate completions from current policy")
    print("   - Score them with the reward model")
    print("   - Update policy to maximize rewards")
    print("   - Add KL penalty to prevent over-optimization\n")

    print("4. EVALUATION")
    print("   - Compare base model vs RLHF-tuned model")
    print("   - Measure average reward scores")
    print("   - Analyze improvement in response quality\n")

    # Step 4: Quick stats
    print("-" * 70)
    print("STEP 4: Next Steps")
    print("-" * 70 + "\n")

    print("To run the full pipeline:\n")

    print("Option 1: Run complete pipeline")
    print("  python run_full_pipeline.py\n")

    print("Option 2: Run step by step")
    print("  1. python generate_preference_data.py")
    print("  2. python train_reward_model.py")
    print("  3. python train_rlhf_ppo.py")
    print("  4. python evaluate.py")
    print("  5. python visualize_results.py\n")

    print("Option 3: Quick test (CPU-friendly)")
    print("  Edit config.py to use smaller settings:")
    print("    - num_samples = 100")
    print("    - batch_size = 2")
    print("    - num_epochs = 1")
    print("    - total_ppo_epochs = 10\n")

    print("Interactive testing:")
    print("  python inference.py\n")

    print("="*70)
    print("DEMO COMPLETE!")
    print("="*70 + "\n")

    print("Key Takeaways:")
    print("  • RLHF aligns models with human preferences")
    print("  • Reward model learns to score completions")
    print("  • PPO optimizes the model to maximize rewards")
    print("  • Result: Better, more helpful, and safer outputs\n")


if __name__ == "__main__":
    quick_demo()
