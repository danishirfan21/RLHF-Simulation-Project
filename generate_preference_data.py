"""
Generate preference dataset for RLHF training

This module creates a synthetic preference dataset by:
1. Generating multiple completions for each prompt
2. Ranking them based on quality criteria (grammar, helpfulness, tone)
3. Creating preference pairs (chosen vs rejected)
"""
import json
import random
from typing import List, Dict, Tuple
import numpy as np
from tqdm import tqdm
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from config import DataConfig, ModelConfig, ProjectPaths


class PreferenceDataGenerator:
    """Generate preference pairs for RLHF training"""

    def __init__(self, model_config: ModelConfig, data_config: DataConfig):
        self.model_config = model_config
        self.data_config = data_config

        # Load base model for generation
        print(f"Loading base model: {model_config.model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_config.model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_config.model_name,
            torch_dtype=torch.float32
        )

        # Set random seeds
        random.seed(data_config.seed)
        np.random.seed(data_config.seed)
        torch.manual_seed(data_config.seed)

    def get_prompts(self) -> List[str]:
        """
        Generate diverse prompts for testing
        In a real scenario, you'd use actual user prompts
        """
        prompts = [
            # Questions
            "How do I learn Python programming?",
            "What are the benefits of exercise?",
            "Explain quantum computing in simple terms.",
            "What is the capital of France?",
            "How does photosynthesis work?",

            # Instructions
            "Write a short poem about nature.",
            "Give me three tips for better sleep.",
            "Explain the water cycle.",
            "Describe how to make a paper airplane.",
            "Tell me about the history of computers.",

            # Conversation starters
            "I'm feeling stressed today.",
            "Can you help me understand climate change?",
            "What's the best way to learn a new language?",
            "I need advice on time management.",
            "How can I improve my writing skills?",

            # Technical questions
            "What is machine learning?",
            "How do neural networks work?",
            "Explain the difference between AI and ML.",
            "What is cloud computing?",
            "How does encryption work?",

            # Creative prompts
            "Write a story about a robot.",
            "Describe your ideal vacation.",
            "What would you do with a million dollars?",
            "Imagine life in the year 3000.",
            "Create a recipe for a new dish.",

            # Reasoning
            "Why is the sky blue?",
            "How do airplanes fly?",
            "What causes seasons?",
            "Why do we dream?",
            "How does the internet work?",
        ]

        # Expand to meet num_samples requirement
        while len(prompts) < self.data_config.num_samples:
            prompts.extend(prompts[:self.data_config.num_samples - len(prompts)])

        return prompts[:self.data_config.num_samples]

    def generate_completions(self, prompt: str, num_completions: int = 4) -> List[str]:
        """Generate multiple completions with varying quality"""
        completions = []

        for i in range(num_completions):
            # Vary temperature and parameters to get diverse outputs
            temp = 0.5 + (i * 0.3)  # Range from 0.5 to 1.4
            top_p = 0.8 + (i * 0.05)

            inputs = self.tokenizer(prompt, return_tensors="pt", padding=True)

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.model_config.max_length,
                    temperature=min(temp, 1.5),
                    top_p=min(top_p, 0.95),
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id,
                    num_return_sequences=1,
                )

            completion = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            # Remove the prompt from completion
            completion = completion[len(prompt):].strip()
            completions.append(completion)

        return completions

    def score_completion(self, prompt: str, completion: str) -> float:
        """
        Simulated scoring function for completion quality

        In a real RLHF setup, this would be human feedback.
        Here we simulate preferences based on:
        - Length (not too short, not too long)
        - Grammar heuristics
        - Helpfulness indicators
        """
        score = 0.0

        # Length scoring (prefer 20-200 characters)
        length = len(completion)
        if 20 <= length <= 200:
            score += 1.0
        elif length < 20:
            score += 0.3  # Too short
        elif length > 300:
            score += 0.5  # Too verbose

        # Grammar and quality heuristics
        # Prefer complete sentences
        if completion.endswith(('.', '!', '?')):
            score += 0.5

        # Penalize very short responses
        if len(completion.split()) >= 5:
            score += 0.5

        # Reward responses that seem informative
        informative_words = ['because', 'therefore', 'however', 'example',
                            'such as', 'including', 'first', 'second']
        if any(word in completion.lower() for word in informative_words):
            score += 0.5

        # Penalize repetition
        words = completion.lower().split()
        if len(words) != len(set(words)):
            repetition_rate = 1 - (len(set(words)) / max(len(words), 1))
            score -= repetition_rate * 0.5

        # Add some randomness to simulate human variability
        score += random.gauss(0, 0.1)

        return max(0.0, score)

    def create_preference_pairs(self, prompt: str, completions: List[str]) -> List[Dict]:
        """Create preference pairs from completions"""
        # Score all completions
        scored = [(completion, self.score_completion(prompt, completion))
                  for completion in completions]
        scored.sort(key=lambda x: x[1], reverse=True)

        pairs = []

        # Create pairs: better vs worse
        for i in range(len(scored) - 1):
            if scored[i][1] > scored[i + 1][1]:  # Only if clear preference
                pairs.append({
                    "prompt": prompt,
                    "chosen": scored[i][0],
                    "rejected": scored[i + 1][0],
                    "chosen_score": float(scored[i][1]),
                    "rejected_score": float(scored[i + 1][1])
                })

        return pairs

    def generate_dataset(self) -> Dict[str, List[Dict]]:
        """Generate the full preference dataset"""
        print("Generating preference dataset...")
        prompts = self.get_prompts()

        all_pairs = []

        for prompt in tqdm(prompts, desc="Processing prompts"):
            completions = self.generate_completions(
                prompt,
                num_completions=self.data_config.num_comparisons_per_prompt + 2
            )
            pairs = self.create_preference_pairs(prompt, completions)
            all_pairs.extend(pairs[:self.data_config.num_comparisons_per_prompt])

        # Shuffle and split
        random.shuffle(all_pairs)

        train_size = int(len(all_pairs) * self.data_config.train_split)
        val_size = int(len(all_pairs) * self.data_config.val_split)

        dataset = {
            "train": all_pairs[:train_size],
            "validation": all_pairs[train_size:train_size + val_size],
            "test": all_pairs[train_size + val_size:]
        }

        print(f"\nDataset statistics:")
        print(f"  Training samples: {len(dataset['train'])}")
        print(f"  Validation samples: {len(dataset['validation'])}")
        print(f"  Test samples: {len(dataset['test'])}")

        return dataset

    def save_dataset(self, dataset: Dict[str, List[Dict]], paths: ProjectPaths):
        """Save dataset to disk"""
        paths.create_dirs()

        for split, data in dataset.items():
            output_path = f"{paths.data_dir}/preferences_{split}.json"
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            print(f"Saved {split} split to {output_path}")


def main():
    """Main execution function"""
    model_config = ModelConfig()
    data_config = DataConfig()
    paths = ProjectPaths()

    generator = PreferenceDataGenerator(model_config, data_config)
    dataset = generator.generate_dataset()
    generator.save_dataset(dataset, paths)

    print("\n✓ Preference dataset generation complete!")


if __name__ == "__main__":
    main()
