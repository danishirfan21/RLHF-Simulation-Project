"""
Train Reward Model for RLHF

This module trains a reward model that learns to predict human preferences.
The reward model takes a (prompt, completion) pair and outputs a scalar reward.
"""
import json
import os
from typing import Dict, List, Optional
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    AutoConfig,
    get_linear_schedule_with_warmup,
    TrainingArguments,
    Trainer
)
from dataclasses import dataclass
import numpy as np
from tqdm import tqdm

from config import RewardModelConfig, ProjectPaths


class PreferenceDataset(Dataset):
    """Dataset for preference learning"""

    def __init__(
        self,
        data_path: str,
        tokenizer,
        max_length: int = 128
    ):
        with open(data_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)

        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        # Tokenize chosen and rejected completions
        prompt = item['prompt']
        chosen = prompt + " " + item['chosen']
        rejected = prompt + " " + item['rejected']

        chosen_tokens = self.tokenizer(
            chosen,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        rejected_tokens = self.tokenizer(
            rejected,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        return {
            'chosen_input_ids': chosen_tokens['input_ids'].squeeze(),
            'chosen_attention_mask': chosen_tokens['attention_mask'].squeeze(),
            'rejected_input_ids': rejected_tokens['input_ids'].squeeze(),
            'rejected_attention_mask': rejected_tokens['attention_mask'].squeeze(),
        }


class RewardModel(nn.Module):
    """
    Reward model that outputs a scalar reward for a given (prompt, completion) pair
    """

    def __init__(self, base_model_name: str):
        super().__init__()

        # Use sequence classification model with 1 output (reward score)
        config = AutoConfig.from_pretrained(base_model_name)
        config.num_labels = 1

        self.model = AutoModelForSequenceClassification.from_pretrained(
            base_model_name,
            config=config
        )

        # Initialize the reward head
        if hasattr(self.model, 'score'):
            self.model.score.weight.data.normal_(mean=0.0, std=0.02)
            if self.model.score.bias is not None:
                self.model.score.bias.data.zero_()

    def forward(self, input_ids, attention_mask):
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        # Return the logit as the reward
        return outputs.logits.squeeze(-1)


class RewardModelTrainer:
    """Trainer for the reward model using preference pairs"""

    def __init__(self, config: RewardModelConfig, paths: ProjectPaths):
        self.config = config
        self.paths = paths

        # Setup device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(config.base_model)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load model
        self.model = RewardModel(config.base_model)
        self.model.to(self.device)

        # Load datasets
        self.train_dataset = PreferenceDataset(
            f"{paths.data_dir}/preferences_train.json",
            self.tokenizer,
            config.max_length
        )

        self.val_dataset = PreferenceDataset(
            f"{paths.data_dir}/preferences_validation.json",
            self.tokenizer,
            config.max_length
        )

        # Create dataloaders
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=config.batch_size,
            shuffle=True
        )

        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=config.batch_size,
            shuffle=False
        )

        # Setup optimizer and scheduler
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate
        )

        total_steps = len(self.train_loader) * config.num_epochs
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=config.warmup_steps,
            num_training_steps=total_steps
        )

        self.loss_fn = nn.BCEWithLogitsLoss()

    def compute_loss(self, batch):
        """
        Compute ranking loss for preference pairs

        The model should assign higher reward to chosen completions
        """
        # Get rewards for chosen and rejected
        chosen_rewards = self.model(
            batch['chosen_input_ids'].to(self.device),
            batch['chosen_attention_mask'].to(self.device)
        )

        rejected_rewards = self.model(
            batch['rejected_input_ids'].to(self.device),
            batch['rejected_attention_mask'].to(self.device)
        )

        # Compute ranking loss: we want chosen > rejected
        # Using logistic loss: -log(sigmoid(chosen - rejected))
        logits = chosen_rewards - rejected_rewards
        labels = torch.ones_like(logits)  # We want this difference to be positive

        loss = self.loss_fn(logits, labels)

        # Compute accuracy (how often chosen > rejected)
        with torch.no_grad():
            accuracy = (chosen_rewards > rejected_rewards).float().mean()

        return loss, accuracy

    def train_epoch(self, epoch: int):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        total_acc = 0

        progress_bar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{self.config.num_epochs}")

        for batch_idx, batch in enumerate(progress_bar):
            self.optimizer.zero_grad()

            loss, acc = self.compute_loss(batch)
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)

            self.optimizer.step()
            self.scheduler.step()

            total_loss += loss.item()
            total_acc += acc.item()

            # Update progress bar
            avg_loss = total_loss / (batch_idx + 1)
            avg_acc = total_acc / (batch_idx + 1)
            progress_bar.set_postfix({
                'loss': f'{avg_loss:.4f}',
                'acc': f'{avg_acc:.4f}',
                'lr': f'{self.scheduler.get_last_lr()[0]:.2e}'
            })

        return total_loss / len(self.train_loader), total_acc / len(self.train_loader)

    def validate(self):
        """Validate the model"""
        self.model.eval()
        total_loss = 0
        total_acc = 0

        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validating"):
                loss, acc = self.compute_loss(batch)
                total_loss += loss.item()
                total_acc += acc.item()

        return total_loss / len(self.val_loader), total_acc / len(self.val_loader)

    def train(self):
        """Full training loop"""
        print(f"\nStarting reward model training...")
        print(f"Training samples: {len(self.train_dataset)}")
        print(f"Validation samples: {len(self.val_dataset)}")

        best_val_acc = 0.0

        for epoch in range(self.config.num_epochs):
            train_loss, train_acc = self.train_epoch(epoch)
            val_loss, val_acc = self.validate()

            print(f"\nEpoch {epoch+1}/{self.config.num_epochs}")
            print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                self.save_model("best")
                print(f"  ✓ New best model saved! (Val Acc: {val_acc:.4f})")

        # Save final model
        self.save_model("final")
        print(f"\n✓ Training complete! Best validation accuracy: {best_val_acc:.4f}")

    def save_model(self, suffix: str = "final"):
        """Save the reward model"""
        save_path = f"{self.paths.models_dir}/reward_model_{suffix}"
        os.makedirs(save_path, exist_ok=True)

        # Save model and tokenizer
        self.model.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)

        print(f"Model saved to {save_path}")


def main():
    """Main execution function"""
    config = RewardModelConfig()
    paths = ProjectPaths()
    paths.create_dirs()

    # Check if data exists
    train_data_path = f"{paths.data_dir}/preferences_train.json"
    if not os.path.exists(train_data_path):
        print(f"Error: Training data not found at {train_data_path}")
        print("Please run generate_preference_data.py first!")
        return

    trainer = RewardModelTrainer(config, paths)
    trainer.train()


if __name__ == "__main__":
    main()
