"""
Full RLHF Pipeline Runner

This script runs the complete RLHF pipeline:
1. Generate preference dataset
2. Train reward model
3. Run RLHF training with PPO
4. Evaluate results

Use this for a complete end-to-end run.
"""
import os
import sys
import argparse
import subprocess
from datetime import datetime

from config import ProjectPaths, DataConfig, RewardModelConfig, PPOConfig


def print_banner(text):
    """Print a formatted banner"""
    print("\n" + "="*70)
    print(text.center(70))
    print("="*70 + "\n")


def run_step(step_name, script_name, description):
    """Run a single pipeline step"""
    print_banner(f"STEP: {step_name}")
    print(f"Description: {description}\n")

    command = [sys.executable, script_name]
    print(f"Running: {' '.join(command)}\n")

    result = subprocess.run(command, capture_output=True, text=True)

    if result.returncode != 0:
        print(f"\n✗ Error in {step_name}!")
        print(f"Command 'f{' '.join(command)}' failed with exit code {result.returncode}")
        print("\n--- STDOUT ---")
        print(result.stdout)
        print("\n--- STDERR ---")
        print(result.stderr)
        print("----------------")
        sys.exit(1)

    print(f"\n✓ {step_name} completed successfully!\n")


def run_verification():
    """Run the setup verification step."""
    print_banner("STEP: 0. Environment Verification")
    print("Description: Verifying environment setup...\n")

    command = [sys.executable, "verify_setup.py"]
    print(f"Running: {' '.join(command)}\n")

    result = subprocess.run(command, capture_output=True, text=True)

    if result.returncode != 0:
        print("\n✗ Environment verification failed!")
        print(f"Command 'f{' '.join(command)}' failed with exit code {result.returncode}")
        print("\n--- STDOUT ---")
        print(result.stdout)
        print("\n--- STDERR ---")
        print(result.stderr)
        print("----------------")
        sys.exit(1)

    print("\n✓ Environment verification completed successfully!\n")


def main():
    parser = argparse.ArgumentParser(description="Run full RLHF pipeline")
    parser.add_argument(
        "--skip-data",
        action="store_true",
        help="Skip data generation (use existing data)"
    )
    parser.add_argument(
        "--skip-reward",
        action="store_true",
        help="Skip reward model training (use existing model)"
    )
    parser.add_argument(
        "--skip-rlhf",
        action="store_true",
        help="Skip RLHF training (only generate data and train reward model)"
    )
    parser.add_argument(
        "--skip-eval",
        action="store_true",
        help="Skip evaluation"
    )

    args = parser.parse_args()

    start_time = datetime.now()

    print_banner("RLHF FULL PIPELINE")

    # Step 0: Verification
    run_verification()

    print("This will run the complete RLHF training pipeline:")
    print("  1. Generate preference dataset")
    print("  2. Train reward model")
    print("  3. RLHF training with PPO")
    print("  4. Evaluate results")
    print()

    # Create directories
    paths = ProjectPaths()
    paths.create_dirs()
    print("✓ Project directories created\n")

    # Step 1: Generate preference data
    if not args.skip_data:
        run_step(
            "1. Data Generation",
            "generate_preference_data.py",
            "Generating synthetic preference dataset..."
        )
    else:
        print_banner("STEP: 1. Data Generation (SKIPPED)")
        print("Using existing preference data\n")

    # Step 2: Train reward model
    if not args.skip_reward:
        run_step(
            "2. Reward Model Training",
            "train_reward_model.py",
            "Training reward model to predict preferences..."
        )
    else:
        print_banner("STEP: 2. Reward Model Training (SKIPPED)")
        print("Using existing reward model\n")

    # Step 3: RLHF training with PPO
    if not args.skip_rlhf:
        run_step(
            "3. RLHF Training (PPO)",
            "train_rlhf_ppo.py",
            "Fine-tuning model with PPO using reward signals..."
        )
    else:
        print_banner("STEP: 3. RLHF Training (SKIPPED)")

    # Step 4: Evaluation
    if not args.skip_eval and not args.skip_rlhf:
        run_step(
            "4. Evaluation",
            "evaluate.py",
            "Comparing base model vs RLHF-trained model..."
        )
    else:
        print_banner("STEP: 4. Evaluation (SKIPPED)")

    # Summary
    end_time = datetime.now()
    duration = end_time - start_time

    print_banner("PIPELINE COMPLETE!")
    print(f"Total time: {duration}")
    print()
    print("Next steps:")
    print("  - Review results in ./results/evaluation_results.json")
    print("  - Test the model interactively: python inference.py")
    print("  - Compare with base model: python inference.py --use-base")
    print()
    print("✓ All done!\n")


if __name__ == "__main__":
    main()
