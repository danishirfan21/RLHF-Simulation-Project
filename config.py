"""
Configuration file for RLHF Simulation Project
"""
import os
import torch
from dataclasses import dataclass
from typing import Optional


@dataclass
class ModelConfig:
    """Base model configuration"""
    model_name: str = "gpt2"  # Can use "gpt2", "gpt2-medium", "t5-small", etc.
    max_length: int = 128
    temperature: float = 0.7
    top_p: float = 0.9
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class DataConfig:
    """Dataset configuration"""
    num_samples: int = 1000
    num_comparisons_per_prompt: int = 2
    train_split: float = 0.8
    val_split: float = 0.1
    test_split: float = 0.1
    seed: int = 42

    # Preference criteria
    criteria: str = "grammatical_and_helpful"  # Options: "grammatical", "helpful", "grammatical_and_helpful"


@dataclass
class RewardModelConfig:
    """Reward model training configuration"""
    base_model: str = "gpt2"
    num_epochs: int = 3
    batch_size: int = 8
    learning_rate: float = 1e-5
    warmup_steps: int = 100
    max_length: int = 128
    gradient_accumulation_steps: int = 1
    eval_steps: int = 100
    save_steps: int = 500
    logging_steps: int = 50


@dataclass
class PPOConfig:
    """PPO training configuration"""
    base_model: str = "gpt2"
    reward_model_path: str = "./models/reward_model"

    # PPO hyperparameters
    learning_rate: float = 1.41e-5
    batch_size: int = 8
    mini_batch_size: int = 4
    gradient_accumulation_steps: int = 1
    ppo_epochs: int = 4

    # Training
    total_ppo_epochs: int = 100
    max_length: int = 128

    # PPO specific
    init_kl_coef: float = 0.2
    target_kl: float = 6.0
    adap_kl_ctrl: bool = True
    gamma: float = 1.0
    lam: float = 0.95
    cliprange: float = 0.2
    cliprange_value: float = 0.2
    vf_coef: float = 0.1

    # Logging
    log_with: Optional[str] = None  # "wandb" if you want to use W&B
    project_name: str = "rlhf-simulation"
    seed: int = 42


@dataclass
class ProjectPaths:
    """Project directory paths"""
    root: str = "."
    data_dir: str = "./data"
    models_dir: str = "./models"
    checkpoints_dir: str = "./checkpoints"
    logs_dir: str = "./logs"
    results_dir: str = "./results"

    def create_dirs(self):
        """Create all project directories"""
        for path in [self.data_dir, self.models_dir, self.checkpoints_dir,
                     self.logs_dir, self.results_dir]:
            os.makedirs(path, exist_ok=True)
