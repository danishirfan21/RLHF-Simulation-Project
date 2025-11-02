# RLHF Simulation Project

> **Reinforcement Learning from Human Feedback (RLHF)** implementation for language model alignment

This project demonstrates a complete RLHF pipeline for fine-tuning language models using simulated human preferences. It showcases alignment research and model preference tuning skills using PyTorch, Transformers, and TRL (Hugging Face's Reinforcement Learning library).

## Overview

RLHF is a technique used to align language models with human preferences. This project implements the full pipeline:

1. **Preference Data Generation**: Create synthetic preference pairs by generating multiple completions and ranking them
2. **Reward Model Training**: Train a model to predict human preferences
3. **PPO Fine-tuning**: Use Proximal Policy Optimization to fine-tune the base model to maximize reward

## Key Features

- Complete RLHF implementation from scratch
- Simulated human feedback based on quality heuristics
- Reward model training with preference pairs
- PPO-based reinforcement learning fine-tuning
- Comprehensive evaluation and comparison tools
- Interactive inference interface
- Modular and extensible codebase

## Project Structure

```
RLHF Simulation Project/
│
├── config.py                      # Configuration classes for all components
├── requirements.txt               # Python dependencies
│
├── generate_preference_data.py    # Generate synthetic preference dataset
├── train_reward_model.py          # Train reward model on preferences
├── train_rlhf_ppo.py             # RLHF training with PPO
│
├── evaluate.py                    # Evaluate and compare models
├── inference.py                   # Interactive inference script
│
├── data/                          # Generated datasets
├── models/                        # Trained models
├── checkpoints/                   # Training checkpoints
├── results/                       # Evaluation results
└── logs/                          # Training logs
```

## Installation

### Prerequisites

- Python 3.8+
- PyTorch 2.0+
- CUDA (optional, for GPU acceleration)

### Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Or install individually
pip install torch transformers datasets trl peft accelerate
```

## Quick Start

### 1. Generate Preference Dataset

First, generate synthetic preference pairs:

```bash
python generate_preference_data.py
```

This creates training data by:
- Generating multiple completions for various prompts
- Scoring completions based on quality heuristics (length, grammar, informativeness)
- Creating preference pairs (chosen vs rejected)

**Output**: `data/preferences_train.json`, `data/preferences_validation.json`, `data/preferences_test.json`

### 2. Train Reward Model

Train a model to predict human preferences:

```bash
python train_reward_model.py
```

The reward model learns to assign higher scores to preferred completions.

**Output**: `models/reward_model_best/`, `models/reward_model_final/`

### 3. RLHF Training with PPO

Fine-tune the base model using reinforcement learning:

```bash
python train_rlhf_ppo.py
```

This uses PPO to optimize the model to generate high-reward outputs.

**Output**: `models/rlhf_model_final/`, `checkpoints/`

### 4. Evaluate Models

Compare base model vs RLHF-trained model:

```bash
python evaluate.py
```

This generates responses from both models and compares their reward scores.

**Output**: `results/evaluation_results.json`

### 5. Interactive Inference

Test the RLHF model interactively:

```bash
# Use RLHF-trained model
python inference.py

# Use base model for comparison
python inference.py --use-base

# Batch generation
python inference.py --prompts "Explain AI" "What is RLHF?" "How to learn Python?"
```

## Configuration

All hyperparameters can be configured in `config.py`:

### Model Configuration
- `model_name`: Base model to use (default: "gpt2")
- `max_length`: Maximum sequence length
- `temperature`: Sampling temperature

### Data Configuration
- `num_samples`: Number of training samples to generate
- `num_comparisons_per_prompt`: Preference pairs per prompt
- `criteria`: Preference criteria (grammatical, helpful, etc.)

### Reward Model Configuration
- `num_epochs`: Training epochs
- `batch_size`: Batch size
- `learning_rate`: Learning rate

### PPO Configuration
- `learning_rate`: PPO learning rate
- `batch_size`: Training batch size
- `ppo_epochs`: Number of PPO epochs per batch
- `init_kl_coef`: Initial KL coefficient
- `target_kl`: Target KL divergence

## Technical Details

### Preference Data Generation

The preference dataset is created by:
1. Generating multiple completions with varying temperature/top_p
2. Scoring based on heuristics:
   - **Length**: Prefer 20-200 characters
   - **Grammar**: Complete sentences with proper punctuation
   - **Informativeness**: Presence of explanatory words
   - **Coherence**: Penalize excessive repetition

### Reward Model

- Architecture: GPT-2 with sequence classification head
- Loss: Binary cross-entropy on preference pairs
- Training: Learns to rank chosen > rejected completions

### PPO Training

- Algorithm: Proximal Policy Optimization
- Objective: Maximize expected reward from reward model
- Constraints: KL divergence penalty to prevent over-optimization

## Results

After training, you should observe:

1. **Higher reward scores** for RLHF model vs base model
2. **More coherent and helpful** responses
3. **Better alignment** with quality criteria

Example improvements:
- More complete and informative answers
- Better grammar and structure
- Reduced repetition and off-topic content

## Customization

### Use Different Base Models

Change the base model in `config.py`:

```python
@dataclass
class ModelConfig:
    model_name: str = "gpt2-medium"  # or "t5-small", "gpt2-large", etc.
```

### Custom Preference Criteria

Modify the `score_completion()` method in `generate_preference_data.py` to implement your own preference criteria.

### Adjust Hyperparameters

Tune hyperparameters in `config.py` for better performance:
- Increase `num_epochs` for more training
- Adjust `learning_rate` for stability
- Modify PPO parameters for different optimization behavior

## Performance Tips

### For CPU Training
- Use smaller models (gpt2, t5-small)
- Reduce batch sizes
- Decrease number of training samples

### For GPU Training
- Use larger models (gpt2-medium, gpt2-large)
- Increase batch sizes
- Enable mixed precision training

### Memory Optimization
```python
# In config.py, reduce:
batch_size = 4
gradient_accumulation_steps = 2
max_length = 64
```

## Monitoring Training

### Using Weights & Biases (Optional)

Enable W&B logging in `config.py`:

```python
@dataclass
class PPOConfig:
    log_with: str = "wandb"
    project_name: str = "my-rlhf-project"
```

Then login:
```bash
wandb login
```

## Troubleshooting

### Out of Memory (OOM)
- Reduce `batch_size`
- Decrease `max_length`
- Use gradient accumulation
- Try a smaller base model

### Poor Reward Model Accuracy
- Generate more preference pairs
- Improve scoring heuristics
- Train for more epochs
- Use a larger base model

### PPO Training Instability
- Reduce `learning_rate`
- Adjust `init_kl_coef`
- Increase `batch_size`
- Modify `cliprange` parameter

## Skills Demonstrated

This project showcases:

- **RLHF Implementation**: Complete pipeline from preference data to fine-tuned model
- **Reinforcement Learning**: PPO algorithm for language model optimization
- **Reward Modeling**: Training models to predict human preferences
- **Model Alignment**: Techniques for aligning AI with desired behaviors
- **PyTorch & Transformers**: Deep learning framework proficiency
- **TRL Library**: Hugging Face's RL for LLMs
- **Experiment Design**: Systematic evaluation and comparison

## Applications

This RLHF approach can be adapted for:

- **Safety alignment**: Train models to avoid harmful outputs
- **Helpfulness**: Optimize for informative and useful responses
- **Style control**: Align with specific writing styles or tones
- **Fact-checking**: Prefer factually accurate completions
- **Domain adaptation**: Specialize models for specific tasks

## References

- [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) (InstructGPT)
- [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) (PPO)
- [Hugging Face TRL Documentation](https://huggingface.co/docs/trl/index)

## License

This project is for educational and research purposes.

## Acknowledgments

- OpenAI for pioneering RLHF research
- Hugging Face for Transformers and TRL libraries
- The open-source AI research community

---

**Author**: Demonstrating alignment research and model preference tuning skills

**Contact**: For questions or collaboration opportunities

**Date**: 2025

---

## Next Steps

To extend this project:

1. **Use Real Human Feedback**: Replace simulated preferences with actual human annotations
2. **Implement DPO**: Try Direct Preference Optimization as an alternative to PPO
3. **Multi-Objective Optimization**: Balance multiple reward signals (helpfulness, safety, etc.)
4. **Constitutional AI**: Add self-critique and refinement loops
5. **Scaling**: Train on larger models and datasets

Happy aligning!
