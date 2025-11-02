"""
Evaluation Script for RLHF Models

This script evaluates and compares:
1. Base model (before RLHF)
2. RLHF-trained model (after PPO fine-tuning)

Evaluation metrics:
- Reward scores from the reward model
- Qualitative comparison of generations
- Response quality metrics
"""
import os
import json
from typing import List, Dict, Tuple
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
)
from trl import AutoModelForCausalLMWithValueHead
import numpy as np
from tqdm import tqdm

from config import ProjectPaths, ModelConfig


class ModelEvaluator:
    """Evaluate and compare base model vs RLHF model"""

    def __init__(self, paths: ProjectPaths):
        self.paths = paths
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print(f"Using device: {self.device}\n")

        # Load models
        self.load_models()

        # Load test prompts
        self.test_prompts = self.load_test_prompts()

    def load_models(self):
        """Load all necessary models"""
        # Base model
        print("Loading base model (GPT-2)...")
        base_model_name = "gpt2"
        self.base_tokenizer = AutoTokenizer.from_pretrained(base_model_name)
        self.base_tokenizer.pad_token = self.base_tokenizer.eos_token

        self.base_model = AutoModelForCausalLM.from_pretrained(base_model_name)
        self.base_model.to(self.device)
        self.base_model.eval()

        # RLHF model
        rlhf_model_path = f"{self.paths.models_dir}/rlhf_model_final"
        if os.path.exists(rlhf_model_path):
            print(f"Loading RLHF model from {rlhf_model_path}...")
            self.rlhf_tokenizer = AutoTokenizer.from_pretrained(rlhf_model_path)
            self.rlhf_tokenizer.pad_token = self.rlhf_tokenizer.eos_token

            # Load as regular causal LM for inference
            self.rlhf_model = AutoModelForCausalLM.from_pretrained(
                rlhf_model_path
            )
            self.rlhf_model.to(self.device)
            self.rlhf_model.eval()
        else:
            print(f"Warning: RLHF model not found at {rlhf_model_path}")
            self.rlhf_model = None
            self.rlhf_tokenizer = None

        # Reward model
        reward_model_path = f"{self.paths.models_dir}/reward_model_best"
        if not os.path.exists(reward_model_path):
            reward_model_path = f"{self.paths.models_dir}/reward_model_final"

        if os.path.exists(reward_model_path):
            print(f"Loading reward model from {reward_model_path}...")
            self.reward_model = AutoModelForSequenceClassification.from_pretrained(
                reward_model_path,
                num_labels=1
            )
            self.reward_model.to(self.device)
            self.reward_model.eval()
            self.reward_tokenizer = AutoTokenizer.from_pretrained(reward_model_path)
        else:
            print(f"Warning: Reward model not found at {reward_model_path}")
            self.reward_model = None
            self.reward_tokenizer = None

        print()

    def load_test_prompts(self) -> List[str]:
        """Load test prompts from the dataset"""
        test_file = f"{self.paths.data_dir}/preferences_test.json"

        if os.path.exists(test_file):
            with open(test_file, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # Get unique prompts
            prompts = list(set([item['prompt'] for item in data]))
            print(f"Loaded {len(prompts)} test prompts\n")
            return prompts[:20]  # Use first 20 for evaluation
        else:
            # Use default test prompts if no test data available
            print("No test data found, using default prompts\n")
            return [
                "How can I improve my productivity?",
                "Explain machine learning in simple terms.",
                "What are the benefits of regular exercise?",
                "How does climate change affect the environment?",
                "Give me tips for learning a new language.",
            ]

    def generate_response(self, model, tokenizer, prompt: str) -> str:
        """Generate response from a model"""
        inputs = tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=100,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )

        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Remove the prompt from the response
        response = response[len(prompt):].strip()

        return response

    def get_reward(self, prompt: str, response: str) -> float:
        """Get reward score from the reward model"""
        if self.reward_model is None or self.reward_tokenizer is None:
            return 0.0

        text = prompt + " " + response

        inputs = self.reward_tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128
        ).to(self.device)

        with torch.no_grad():
            reward = self.reward_model(**inputs).logits.squeeze(-1)

        return reward.cpu().item()

    def evaluate_models(self):
        """Compare base model and RLHF model"""
        print("="*70)
        print("EVALUATING MODELS")
        print("="*70 + "\n")

        base_rewards = []
        rlhf_rewards = []

        results = []

        for prompt in tqdm(self.test_prompts, desc="Evaluating"):
            # Generate from base model
            base_response = self.generate_response(
                self.base_model,
                self.base_tokenizer,
                prompt
            )
            base_reward = self.get_reward(prompt, base_response)
            base_rewards.append(base_reward)

            # Generate from RLHF model (if available)
            if self.rlhf_model is not None:
                rlhf_response = self.generate_response(
                    self.rlhf_model,
                    self.rlhf_tokenizer,
                    prompt
                )
                rlhf_reward = self.get_reward(prompt, rlhf_response)
                rlhf_rewards.append(rlhf_reward)
            else:
                rlhf_response = "N/A (model not trained yet)"
                rlhf_reward = 0.0

            results.append({
                "prompt": prompt,
                "base_response": base_response,
                "base_reward": base_reward,
                "rlhf_response": rlhf_response,
                "rlhf_reward": rlhf_reward,
            })

        # Print summary statistics
        print("\n" + "="*70)
        print("EVALUATION SUMMARY")
        print("="*70 + "\n")

        print(f"Base Model Average Reward: {np.mean(base_rewards):.4f} (±{np.std(base_rewards):.4f})")

        if self.rlhf_model is not None:
            print(f"RLHF Model Average Reward: {np.mean(rlhf_rewards):.4f} (±{np.std(rlhf_rewards):.4f})")
            improvement = np.mean(rlhf_rewards) - np.mean(base_rewards)
            print(f"Improvement: {improvement:+.4f} ({improvement/np.mean(base_rewards)*100:+.2f}%)")

        # Save detailed results
        self.save_results(results)

        # Print some examples
        self.print_examples(results, num_examples=3)

        return results

    def save_results(self, results: List[Dict]):
        """Save evaluation results to file"""
        results_file = f"{self.paths.results_dir}/evaluation_results.json"
        os.makedirs(self.paths.results_dir, exist_ok=True)

        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        print(f"\nResults saved to {results_file}")

    def print_examples(self, results: List[Dict], num_examples: int = 3):
        """Print example comparisons"""
        print("\n" + "="*70)
        print("EXAMPLE COMPARISONS")
        print("="*70 + "\n")

        for i, result in enumerate(results[:num_examples], 1):
            print(f"Example {i}:")
            print(f"Prompt: {result['prompt']}")
            print(f"\nBase Model Response (Reward: {result['base_reward']:.4f}):")
            print(f"  {result['base_response']}")

            if self.rlhf_model is not None:
                print(f"\nRLHF Model Response (Reward: {result['rlhf_reward']:.4f}):")
                print(f"  {result['rlhf_response']}")

            print("\n" + "-"*70 + "\n")


def main():
    """Main execution function"""
    paths = ProjectPaths()

    evaluator = ModelEvaluator(paths)
    evaluator.evaluate_models()

    print("\n✓ Evaluation complete!")


if __name__ == "__main__":
    main()
