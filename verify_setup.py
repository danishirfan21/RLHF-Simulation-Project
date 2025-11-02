"""
Setup Verification Script

Verifies that all dependencies are installed and imports work correctly.
Run this before starting the RLHF pipeline.
"""
import sys
from typing import List, Tuple


def check_import(module_name: str, package_name: str = None) -> Tuple[bool, str]:
    """Check if a module can be imported"""
    try:
        __import__(module_name)
        return True, "✓"
    except ImportError as e:
        pkg = package_name or module_name
        return False, f"✗ (install with: pip install {pkg})"


def verify_setup():
    """Verify all dependencies are installed"""
    print("\n" + "="*70)
    print("SETUP VERIFICATION")
    print("="*70 + "\n")

    # Core dependencies
    checks = [
        # Module name, package name
        ("torch", "torch"),
        ("transformers", "transformers"),
        ("datasets", "datasets"),
        ("trl", "trl"),
        ("peft", "peft"),
        ("accelerate", "accelerate"),
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("sklearn", "scikit-learn"),
        ("tqdm", "tqdm"),
        ("matplotlib", "matplotlib"),
        ("seaborn", "seaborn"),
    ]

    results = []
    all_passed = True

    print("Checking required dependencies:\n")

    for module, package in checks:
        success, status = check_import(module, package)
        results.append((package, status))
        all_passed = all_passed and success
        print(f"  {status} {package}")

    # Check Python version
    print(f"\nPython version: {sys.version}")
    py_version = sys.version_info
    if py_version.major >= 3 and py_version.minor >= 8:
        print("✓ Python version is compatible (3.8+)")
    else:
        print("✗ Python 3.8+ required")
        all_passed = False

    # Check CUDA availability
    try:
        import torch
        print(f"\nCUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"CUDA device: {torch.cuda.get_device_name(0)}")
        else:
            print("Running on CPU (training will be slower)")
    except:
        pass

    # Verify project files
    print("\n" + "-"*70)
    print("Checking project files:\n")

    required_files = [
        "config.py",
        "generate_preference_data.py",
        "train_reward_model.py",
        "train_rlhf_ppo.py",
        "evaluate.py",
        "inference.py",
        "visualize_results.py",
        "utils.py",
        "requirements.txt",
        "README.md",
    ]

    import os
    for filename in required_files:
        if os.path.exists(filename):
            print(f"  ✓ {filename}")
        else:
            print(f"  ✗ {filename} (missing)")
            all_passed = False

    # Try importing project modules
    print("\n" + "-"*70)
    print("Checking project modules:\n")

    try:
        from config import ModelConfig, DataConfig, RewardModelConfig, PPOConfig, ProjectPaths
        print("  ✓ config module imports successfully")
    except Exception as e:
        print(f"  ✗ config module import failed: {e}")
        all_passed = False

    try:
        from utils import set_seed, get_device
        print("  ✓ utils module imports successfully")
    except Exception as e:
        print(f"  ✗ utils module import failed: {e}")
        all_passed = False

    # Final result
    print("\n" + "="*70)
    if all_passed:
        print("✓ ALL CHECKS PASSED!")
        print("="*70 + "\n")
        print("Your environment is ready to run the RLHF pipeline.\n")
        print("Next steps:")
        print("  1. Run quick demo: python quick_demo.py")
        print("  2. Run full pipeline: python run_full_pipeline.py")
        print("  3. Or run step by step - see README.md\n")
    else:
        print("✗ SOME CHECKS FAILED")
        print("="*70 + "\n")
        print("Please install missing dependencies:")
        print("  pip install -r requirements.txt\n")
        print("Or install individually:")
        print("  pip install torch transformers datasets trl peft accelerate\n")

    return all_passed


if __name__ == "__main__":
    success = verify_setup()
    sys.exit(0 if success else 1)
