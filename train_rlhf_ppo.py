"""
RLHF Training with PPO (Proximal Policy Optimization)

This module implements the final stage of RLHF:
1. Load the trained reward model
2. Use PPO to fine-tune the base language model
3. Optimize the model to generate outputs that maximize the reward
"""
import os
import json
from typing import List, Dict
import torch
from tqdm import tqdm
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
)
from datasets import Dataset
from trl import PPOTrainer, PPOConfig as TRLPPOConfig, AutoModelForCausalLMWithValueHead
from trl.core import LengthSampler

from config import PPOConfig, ProjectPaths


class RLHFTrainer:
    """RLHF trainer using PPO algorithm"""

    def __init__(self, config: PPOConfig, paths: ProjectPaths):
        self.config = config
        self.paths = paths

        # Setup device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        # Load tokenizer
        print(f"Loading tokenizer from {config.base_model}...")
        self.tokenizer = AutoTokenizer.from_pretrained(config.base_model)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load the model to be fine-tuned (with value head for PPO)
        print(f"Loading base model: {config.base_model}...")
        self.model = AutoModelForCausalLMWithValueHead.from_pretrained(
            config.base_model
        )

        # Load reward model
        print(f"Loading reward model from {config.reward_model_path}_best...")
        reward_model_path = f"{config.reward_model_path}_best"

        if not os.path.exists(reward_model_path):
            print(f"Warning: Best reward model not found, trying final model...")
            reward_model_path = f"{config.reward_model_path}_final"

        if os.path.exists(reward_model_path):
            self.reward_model = AutoModelForSequenceClassification.from_pretrained(
                reward_model_path,
                num_labels=1
            )
            self.reward_model.to(self.device)
            self.reward_model.eval()
        else:
            raise FileNotFoundError(
                f"Reward model not found at {config.reward_model_path}_best or _final. "
                "Please train the reward model first using train_reward_model.py"
            )

        # Load prompts for training
        self.prompts = self.load_prompts()

        # Build dataset
        self.build_dataset()

        # Setup PPO configuration
        self.setup_ppo()

    def load_prompts(self) -> List[str]:
        """Load prompts from the preference dataset"""
        prompts_file = f"{self.paths.data_dir}/preferences_train.json"

        if not os.path.exists(prompts_file):
            raise FileNotFoundError(
                f"Training data not found at {prompts_file}. "
                "Please run generate_preference_data.py first!"
            )

        with open(prompts_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # Extract unique prompts
        prompts = list(set([item['prompt'] for item in data]))
        print(f"Loaded {len(prompts)} unique prompts for RLHF training")

        return prompts

    def build_dataset(self):
        """Build dataset for PPO training"""
        # Create dataset from prompts
        dataset_dict = {
            "query": self.prompts,
        }

        self.dataset = Dataset.from_dict(dataset_dict)

        # Tokenize the dataset
        def tokenize(sample):
            sample["input_ids"] = self.tokenizer.encode(
                sample["query"],
                padding=False,
                truncation=True,
                max_length=self.config.max_length
            )
            sample["query"] = sample["query"]
            return sample

        self.dataset = self.dataset.map(tokenize, batched=False)
        self.dataset.set_format(type="torch")

    def setup_ppo(self):
        """Setup PPO configuration and trainer"""
        # Configure PPO parameters using TRL's PPOConfig
        ppo_config = TRLPPOConfig(
            model_name=self.config.base_model,
            learning_rate=self.config.learning_rate,
            batch_size=self.config.batch_size,
            mini_batch_size=self.config.mini_batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            ppo_epochs=self.config.ppo_epochs,
            init_kl_coef=self.config.init_kl_coef,
            target=self.config.target_kl,
            adap_kl_ctrl=self.config.adap_kl_ctrl,
            gamma=self.config.gamma,
            lam=self.config.lam,
            cliprange=self.config.cliprange,
            cliprange_value=self.config.cliprange_value,
            vf_coef=self.config.vf_coef,
            seed=self.config.seed,
        )

        # Create PPO trainer
        self.ppo_trainer = PPOTrainer(
            config=ppo_config,
            model=self.model,
            tokenizer=self.tokenizer,
            dataset=self.dataset,
        )

        print("PPO Trainer initialized successfully")

    def get_reward(self, query: str, response: str) -> float:
        """
        Get reward score from the reward model
        """
        # Combine query and response
        text = query + " " + response

        # Tokenize
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.config.max_length
        ).to(self.device)

        # Get reward
        with torch.no_grad():
            reward = self.reward_model(**inputs).logits.squeeze(-1)

        return reward.cpu()

    def train(self):
        """Main RLHF training loop using PPO"""
        print("\n" + "="*50)
        print("Starting RLHF Training with PPO")
        print("="*50 + "\n")

        generation_kwargs = {
            "max_new_tokens": self.config.max_length,
            "top_p": 0.9,
            "temperature": 0.7,
            "do_sample": True,
            "pad_token_id": self.tokenizer.eos_token_id,
        }

        # Training loop
        for epoch in range(self.config.total_ppo_epochs):
            print(f"\n--- Epoch {epoch + 1}/{self.config.total_ppo_epochs} ---")

            epoch_rewards = []

            # Process batches
            for batch in tqdm(
                self.ppo_trainer.dataloader,
                desc=f"PPO Epoch {epoch+1}"
            ):
                query_tensors = batch["input_ids"]

                # Generate responses
                response_tensors = self.ppo_trainer.generate(
                    query_tensors,
                    return_prompt=False,
                    **generation_kwargs
                )

                # Decode responses
                batch_queries = [
                    self.tokenizer.decode(q.squeeze(), skip_special_tokens=True)
                    for q in query_tensors
                ]
                batch_responses = [
                    self.tokenizer.decode(r.squeeze(), skip_special_tokens=True)
                    for r in response_tensors
                ]

                # Compute rewards
                rewards = []
                for query, response in zip(batch_queries, batch_responses):
                    reward = self.get_reward(query, response)
                    rewards.append(reward)

                # Convert to tensors
                rewards = [torch.tensor(r) for r in rewards]

                # Run PPO step
                stats = self.ppo_trainer.step(query_tensors, response_tensors, rewards)

                # Log statistics
                mean_reward = torch.tensor(rewards).mean().item()
                epoch_rewards.append(mean_reward)

            # Epoch summary
            avg_epoch_reward = sum(epoch_rewards) / len(epoch_rewards) if epoch_rewards else 0
            print(f"\nEpoch {epoch + 1} Summary:")
            print(f"  Average Reward: {avg_epoch_reward:.4f}")

            # Save checkpoint every 10 epochs
            if (epoch + 1) % 10 == 0:
                self.save_checkpoint(epoch + 1)

            # Sample some generations to monitor progress
            if (epoch + 1) % 5 == 0:
                self.sample_generations()

        # Save final model
        self.save_model("final")
        print("\n✓ RLHF Training complete!")

    def sample_generations(self, num_samples: int = 3):
        """Generate sample outputs to monitor training progress"""
        print("\n--- Sample Generations ---")

        sample_prompts = self.prompts[:num_samples]

        for prompt in sample_prompts:
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=100,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id,
                )

            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            response = response[len(prompt):].strip()

            # Get reward for this generation
            reward = self.get_reward(prompt, response)

            print(f"\nPrompt: {prompt}")
            print(f"Response: {response}")
            print(f"Reward: {reward.item():.4f}")

        print("\n" + "-"*50)

    def save_checkpoint(self, epoch: int):
        """Save training checkpoint"""
        checkpoint_path = f"{self.paths.checkpoints_dir}/rlhf_epoch_{epoch}"
        os.makedirs(checkpoint_path, exist_ok=True)

        self.model.save_pretrained(checkpoint_path)
        self.tokenizer.save_pretrained(checkpoint_path)

        print(f"  Checkpoint saved to {checkpoint_path}")

    def save_model(self, suffix: str = "final"):
        """Save the final RLHF model"""
        save_path = f"{self.paths.models_dir}/rlhf_model_{suffix}"
        os.makedirs(save_path, exist_ok=True)

        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)

        print(f"Model saved to {save_path}")


def main():
    """Main execution function"""
    config = PPOConfig()
    paths = ProjectPaths()
    paths.create_dirs()

    trainer = RLHFTrainer(config, paths)
    trainer.train()


if __name__ == "__main__":
    main()
