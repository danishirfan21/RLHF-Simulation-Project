"""
Utility functions for RLHF project
"""
import os
import json
import random
import numpy as np
import torch
from typing import Dict, List, Any, Optional


def set_seed(seed: int):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_json(data: Any, filepath: str):
    """Save data to JSON file"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"Saved: {filepath}")


def load_json(filepath: str) -> Any:
    """Load data from JSON file"""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")

    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)

    return data


def count_parameters(model: torch.nn.Module) -> int:
    """Count trainable parameters in a model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def format_number(num: int) -> str:
    """Format large numbers with K, M, B suffixes"""
    if num >= 1_000_000_000:
        return f"{num / 1_000_000_000:.2f}B"
    elif num >= 1_000_000:
        return f"{num / 1_000_000:.2f}M"
    elif num >= 1_000:
        return f"{num / 1_000:.2f}K"
    else:
        return str(num)


def get_model_info(model: torch.nn.Module) -> Dict[str, Any]:
    """Get information about a model"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = count_parameters(model)

    return {
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "total_parameters_formatted": format_number(total_params),
        "trainable_parameters_formatted": format_number(trainable_params),
    }


def print_model_info(model: torch.nn.Module, model_name: str = "Model"):
    """Print model information"""
    info = get_model_info(model)

    print(f"\n{model_name} Information:")
    print(f"  Total Parameters: {info['total_parameters_formatted']}")
    print(f"  Trainable Parameters: {info['trainable_parameters_formatted']}")
    print()


def compute_perplexity(loss: float) -> float:
    """Compute perplexity from loss"""
    return np.exp(loss)


def batch_texts(texts: List[str], batch_size: int) -> List[List[str]]:
    """Batch a list of texts"""
    return [texts[i:i + batch_size] for i in range(0, len(texts), batch_size)]


def truncate_text(text: str, max_length: int = 100, suffix: str = "...") -> str:
    """Truncate text to maximum length"""
    if len(text) <= max_length:
        return text
    return text[:max_length - len(suffix)] + suffix


def ensure_dirs(*paths: str):
    """Ensure directories exist"""
    for path in paths:
        os.makedirs(path, exist_ok=True)


def get_device() -> torch.device:
    """Get available device (CUDA, MPS, or CPU)"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


def print_gpu_info():
    """Print GPU information if available"""
    if torch.cuda.is_available():
        print("\nGPU Information:")
        print(f"  Device: {torch.cuda.get_device_name(0)}")
        print(f"  Memory Allocated: {torch.cuda.memory_allocated(0) / 1024**3:.2f} GB")
        print(f"  Memory Cached: {torch.cuda.memory_reserved(0) / 1024**3:.2f} GB")
        print()
    else:
        print("\nNo GPU available. Using CPU.\n")


class AverageMeter:
    """Compute and store the average and current value"""

    def __init__(self, name: str = ""):
        self.name = name
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        return f"{self.name}: {self.avg:.4f}"


def format_time(seconds: float) -> str:
    """Format seconds into human-readable time"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)

    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    elif minutes > 0:
        return f"{minutes}m {secs}s"
    else:
        return f"{secs}s"


def log_metrics(metrics: Dict[str, float], prefix: str = ""):
    """Log metrics in a formatted way"""
    if prefix:
        print(f"\n{prefix}")

    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")


def create_comparison_table(results: List[Dict]) -> str:
    """Create a markdown table comparing results"""
    if not results:
        return "No results to display"

    headers = ["Prompt", "Base Reward", "RLHF Reward", "Improvement"]
    rows = []

    for r in results:
        improvement = r.get('rlhf_reward', 0) - r.get('base_reward', 0)
        rows.append([
            truncate_text(r['prompt'], 40),
            f"{r['base_reward']:.4f}",
            f"{r.get('rlhf_reward', 0):.4f}",
            f"{improvement:+.4f}"
        ])

    # Calculate column widths
    col_widths = [max(len(str(row[i])) for row in [headers] + rows) for i in range(len(headers))]

    # Create table
    table = []
    header_row = " | ".join(h.ljust(w) for h, w in zip(headers, col_widths))
    separator = "-|-".join("-" * w for w in col_widths)

    table.append(header_row)
    table.append(separator)

    for row in rows:
        table.append(" | ".join(str(cell).ljust(w) for cell, w in zip(row, col_widths)))

    return "\n".join(table)


# Example quality metrics
def compute_text_stats(text: str) -> Dict[str, float]:
    """Compute basic statistics about generated text"""
    words = text.split()

    return {
        "length": len(text),
        "word_count": len(words),
        "avg_word_length": np.mean([len(w) for w in words]) if words else 0,
        "unique_words": len(set(words)),
        "unique_ratio": len(set(words)) / len(words) if words else 0,
    }


if __name__ == "__main__":
    # Example usage
    print("Utility functions loaded")
    print(f"Available device: {get_device()}")
    print_gpu_info()
