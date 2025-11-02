"""
Visualization Script for RLHF Results

Create plots and visualizations to analyze:
- Reward distribution comparison
- Training progress
- Quality metrics
"""
import json
import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import Dict, List

from config import ProjectPaths


class ResultsVisualizer:
    """Visualize RLHF training and evaluation results"""

    def __init__(self, paths: ProjectPaths):
        self.paths = paths
        sns.set_style("whitegrid")
        sns.set_palette("husl")

    def load_evaluation_results(self) -> List[Dict]:
        """Load evaluation results"""
        results_file = f"{self.paths.results_dir}/evaluation_results.json"

        if not os.path.exists(results_file):
            print(f"Error: Results file not found at {results_file}")
            print("Please run evaluate.py first!")
            return []

        with open(results_file, 'r', encoding='utf-8') as f:
            results = json.load(f)

        return results

    def plot_reward_distribution(self, results: List[Dict]):
        """Plot reward distribution for base vs RLHF model"""
        base_rewards = [r['base_reward'] for r in results]
        rlhf_rewards = [r['rlhf_reward'] for r in results if r['rlhf_reward'] != 0.0]

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Histogram
        axes[0].hist(base_rewards, alpha=0.6, label='Base Model', bins=15, color='skyblue')
        if rlhf_rewards:
            axes[0].hist(rlhf_rewards, alpha=0.6, label='RLHF Model', bins=15, color='coral')
        axes[0].set_xlabel('Reward Score')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title('Reward Distribution Comparison')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Box plot
        data_to_plot = [base_rewards]
        labels = ['Base Model']

        if rlhf_rewards:
            data_to_plot.append(rlhf_rewards)
            labels.append('RLHF Model')

        bp = axes[1].boxplot(data_to_plot, labels=labels, patch_artist=True)

        # Color the boxes
        colors = ['skyblue', 'coral']
        for patch, color in zip(bp['boxes'], colors[:len(bp['boxes'])]):
            patch.set_facecolor(color)

        axes[1].set_ylabel('Reward Score')
        axes[1].set_title('Reward Score Distribution')
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f'{self.paths.results_dir}/reward_distribution.png', dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {self.paths.results_dir}/reward_distribution.png")

        plt.close()

    def plot_improvement_analysis(self, results: List[Dict]):
        """Plot improvement from base to RLHF"""
        improvements = []

        for r in results:
            if r['rlhf_reward'] != 0.0:
                improvement = r['rlhf_reward'] - r['base_reward']
                improvements.append(improvement)

        if not improvements:
            print("No RLHF results to compare")
            return

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Improvement histogram
        axes[0].hist(improvements, bins=15, color='green', alpha=0.7, edgecolor='black')
        axes[0].axvline(0, color='red', linestyle='--', linewidth=2, label='No Change')
        axes[0].axvline(np.mean(improvements), color='blue', linestyle='--',
                       linewidth=2, label=f'Mean: {np.mean(improvements):.3f}')
        axes[0].set_xlabel('Reward Improvement (RLHF - Base)')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title('Distribution of Improvements')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Percentage improved
        improved = sum(1 for imp in improvements if imp > 0)
        same_or_worse = len(improvements) - improved

        axes[1].pie(
            [improved, same_or_worse],
            labels=['Improved', 'Same or Worse'],
            autopct='%1.1f%%',
            colors=['green', 'red'],
            startangle=90
        )
        axes[1].set_title(f'Proportion of Improved Responses\n({improved}/{len(improvements)})')

        plt.tight_layout()
        plt.savefig(f'{self.paths.results_dir}/improvement_analysis.png', dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {self.paths.results_dir}/improvement_analysis.png")

        plt.close()

    def plot_reward_scatter(self, results: List[Dict]):
        """Scatter plot of base vs RLHF rewards"""
        base_rewards = []
        rlhf_rewards = []

        for r in results:
            if r['rlhf_reward'] != 0.0:
                base_rewards.append(r['base_reward'])
                rlhf_rewards.append(r['rlhf_reward'])

        if not base_rewards:
            print("No RLHF results to compare")
            return

        plt.figure(figsize=(8, 8))

        plt.scatter(base_rewards, rlhf_rewards, alpha=0.6, s=100, color='purple')

        # Add diagonal line (y=x) for reference
        min_val = min(min(base_rewards), min(rlhf_rewards))
        max_val = max(max(base_rewards), max(rlhf_rewards))
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2,
                label='Equal Performance', alpha=0.7)

        plt.xlabel('Base Model Reward')
        plt.ylabel('RLHF Model Reward')
        plt.title('Base vs RLHF Model Rewards')
        plt.legend()
        plt.grid(True, alpha=0.3)

        # Add correlation coefficient
        correlation = np.corrcoef(base_rewards, rlhf_rewards)[0, 1]
        plt.text(0.05, 0.95, f'Correlation: {correlation:.3f}',
                transform=plt.gca().transAxes, fontsize=12,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.tight_layout()
        plt.savefig(f'{self.paths.results_dir}/reward_scatter.png', dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {self.paths.results_dir}/reward_scatter.png")

        plt.close()

    def generate_summary_stats(self, results: List[Dict]):
        """Generate and save summary statistics"""
        base_rewards = [r['base_reward'] for r in results]
        rlhf_rewards = [r['rlhf_reward'] for r in results if r['rlhf_reward'] != 0.0]

        stats = {
            "base_model": {
                "mean": float(np.mean(base_rewards)),
                "std": float(np.std(base_rewards)),
                "min": float(np.min(base_rewards)),
                "max": float(np.max(base_rewards)),
                "median": float(np.median(base_rewards)),
            }
        }

        if rlhf_rewards:
            stats["rlhf_model"] = {
                "mean": float(np.mean(rlhf_rewards)),
                "std": float(np.std(rlhf_rewards)),
                "min": float(np.min(rlhf_rewards)),
                "max": float(np.max(rlhf_rewards)),
                "median": float(np.median(rlhf_rewards)),
            }

            improvements = [r['rlhf_reward'] - r['base_reward']
                          for r in results if r['rlhf_reward'] != 0.0]

            stats["improvement"] = {
                "mean_absolute": float(np.mean(improvements)),
                "mean_relative_pct": float((np.mean(rlhf_rewards) - np.mean(base_rewards)) /
                                          np.mean(base_rewards) * 100),
                "improved_count": int(sum(1 for imp in improvements if imp > 0)),
                "total_count": len(improvements),
                "improved_percentage": float(sum(1 for imp in improvements if imp > 0) /
                                            len(improvements) * 100),
            }

        # Save stats
        stats_file = f"{self.paths.results_dir}/summary_statistics.json"
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2)

        print(f"✓ Saved: {stats_file}")

        # Print summary
        print("\n" + "="*60)
        print("SUMMARY STATISTICS")
        print("="*60)

        print(f"\nBase Model:")
        print(f"  Mean Reward: {stats['base_model']['mean']:.4f} (±{stats['base_model']['std']:.4f})")
        print(f"  Range: [{stats['base_model']['min']:.4f}, {stats['base_model']['max']:.4f}]")

        if 'rlhf_model' in stats:
            print(f"\nRLHF Model:")
            print(f"  Mean Reward: {stats['rlhf_model']['mean']:.4f} (±{stats['rlhf_model']['std']:.4f})")
            print(f"  Range: [{stats['rlhf_model']['min']:.4f}, {stats['rlhf_model']['max']:.4f}]")

            print(f"\nImprovement:")
            print(f"  Absolute: {stats['improvement']['mean_absolute']:+.4f}")
            print(f"  Relative: {stats['improvement']['mean_relative_pct']:+.2f}%")
            print(f"  Improved: {stats['improvement']['improved_count']}/{stats['improvement']['total_count']} "
                  f"({stats['improvement']['improved_percentage']:.1f}%)")

        print("\n" + "="*60 + "\n")

    def visualize_all(self):
        """Generate all visualizations"""
        print("\n" + "="*60)
        print("GENERATING VISUALIZATIONS")
        print("="*60 + "\n")

        results = self.load_evaluation_results()

        if not results:
            print("No results to visualize!")
            return

        print(f"Loaded {len(results)} evaluation results\n")

        # Generate all plots
        self.plot_reward_distribution(results)
        self.plot_improvement_analysis(results)
        self.plot_reward_scatter(results)
        self.generate_summary_stats(results)

        print("\n✓ All visualizations generated successfully!")
        print(f"\nResults saved in: {self.paths.results_dir}/")


def main():
    """Main execution function"""
    paths = ProjectPaths()

    visualizer = ResultsVisualizer(paths)
    visualizer.visualize_all()


if __name__ == "__main__":
    main()
