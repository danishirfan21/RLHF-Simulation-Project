"""
Interactive Inference Script

Test the RLHF-trained model with custom prompts
"""
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification
import argparse

from config import ProjectPaths


class InteractiveModel:
    """Interactive interface for the RLHF model"""

    def __init__(self, model_path: str, reward_model_path: str = None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}\n")

        # Load model and tokenizer
        print(f"Loading model from {model_path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()

        # Load reward model if provided
        self.reward_model = None
        if reward_model_path and os.path.exists(reward_model_path):
            print(f"Loading reward model from {reward_model_path}...")
            self.reward_model = AutoModelForSequenceClassification.from_pretrained(
                reward_model_path,
                num_labels=1
            )
            self.reward_model.to(self.device)
            self.reward_model.eval()
            self.reward_tokenizer = AutoTokenizer.from_pretrained(reward_model_path)

        print("Model loaded successfully!\n")

    def generate(
        self,
        prompt: str,
        max_length: int = 150,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> str:
        """Generate response for a given prompt"""
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_length,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Remove the prompt from the response
        response = response[len(prompt):].strip()

        return response

    def get_reward(self, prompt: str, response: str) -> float:
        """Get reward score if reward model is available"""
        if self.reward_model is None:
            return None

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

    def interactive_mode(self):
        """Run in interactive mode"""
        print("="*70)
        print("INTERACTIVE RLHF MODEL")
        print("="*70)
        print("\nType your prompts below. Type 'quit' or 'exit' to stop.\n")

        while True:
            try:
                prompt = input("Prompt: ").strip()

                if prompt.lower() in ['quit', 'exit', 'q']:
                    print("\nGoodbye!")
                    break

                if not prompt:
                    continue

                print("\nGenerating response...\n")

                response = self.generate(prompt)

                print(f"Response: {response}\n")

                # Show reward if available
                if self.reward_model is not None:
                    reward = self.get_reward(prompt, response)
                    print(f"Reward Score: {reward:.4f}\n")

                print("-"*70 + "\n")

            except KeyboardInterrupt:
                print("\n\nGoodbye!")
                break
            except Exception as e:
                print(f"\nError: {e}\n")

    def batch_generate(self, prompts: list):
        """Generate responses for a batch of prompts"""
        print("="*70)
        print("BATCH GENERATION")
        print("="*70 + "\n")

        for i, prompt in enumerate(prompts, 1):
            print(f"[{i}/{len(prompts)}] Prompt: {prompt}")

            response = self.generate(prompt)
            print(f"Response: {response}")

            if self.reward_model is not None:
                reward = self.get_reward(prompt, response)
                print(f"Reward: {reward:.4f}")

            print("\n" + "-"*70 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Interactive inference with RLHF model")
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Path to the RLHF model (default: ./models/rlhf_model_final)"
    )
    parser.add_argument(
        "--reward-model",
        type=str,
        default=None,
        help="Path to reward model (default: ./models/reward_model_best)"
    )
    parser.add_argument(
        "--use-base",
        action="store_true",
        help="Use base GPT-2 model instead of RLHF model"
    )
    parser.add_argument(
        "--prompts",
        type=str,
        nargs='+',
        help="Batch of prompts to generate responses for"
    )

    args = parser.parse_args()

    paths = ProjectPaths()

    # Determine model path
    if args.use_base:
        model_path = "gpt2"
        print("Using base GPT-2 model\n")
    elif args.model:
        model_path = args.model
    else:
        model_path = f"{paths.models_dir}/rlhf_model_final"
        if not os.path.exists(model_path):
            print(f"RLHF model not found at {model_path}")
            print("Using base GPT-2 model instead\n")
            model_path = "gpt2"

    # Determine reward model path
    if args.reward_model:
        reward_model_path = args.reward_model
    else:
        reward_model_path = f"{paths.models_dir}/reward_model_best"
        if not os.path.exists(reward_model_path):
            reward_model_path = f"{paths.models_dir}/reward_model_final"

    # Initialize model
    interactive = InteractiveModel(model_path, reward_model_path)

    # Run in batch or interactive mode
    if args.prompts:
        interactive.batch_generate(args.prompts)
    else:
        interactive.interactive_mode()


if __name__ == "__main__":
    main()
