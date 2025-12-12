"""
Results Evaluation and Visualization
Generates comprehensive plots and analysis for the paper
"""

import argparse
import json
import logging
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set style for publication-quality plots
sns.set_style("whitegrid")
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['legend.fontsize'] = 9
plt.rcParams['figure.dpi'] = 300

# Fix font issues with subscripts
plt.rcParams['font.family'] = 'DejaVu Sans'


class ResultsEvaluator:
    """
    Evaluates and visualizes experimental results
    """
    
    def __init__(self, experiment_dir):
        """
        Initialize evaluator
        
        Args:
            experiment_dir: Directory containing experiment results
        """
        self.experiment_dir = Path(experiment_dir)
        self.plots_dir = self.experiment_dir / 'plots'
        self.plots_dir.mkdir(exist_ok=True)
        
        self.results = None
        self.predictions = None
        
        logger.info(f"Initialized evaluator for {experiment_dir}")
    
    def load_results(self, results_file):
        """Load results from a specific file"""
        filepath = self.experiment_dir / results_file
        if not filepath.exists():
            logger.warning(f"Results file not found: {results_file}")
            return False
        
        with open(filepath, 'r') as f:
            self.results = json.load(f)
        
        logger.info(f"Loaded results from {results_file}")
        return True
    
    def plot_task_comparison(self):
        """Plot comparison across all tasks"""
        if not self.results or 'results' not in self.results:
            logger.warning("No multi-task results available")
            return
        
        tasks = []
        accuracies = []
        f1_scores = []
        train_times = []
        tfidf_weights = []
        codebert_weights = []
        
        for task_name, task_data in self.results['results'].items():
            if 'proposed' not in task_data:
                continue
            
            proposed = task_data['proposed']
            tasks.append(task_name.replace('task_', 'Task ').upper())
            accuracies.append(proposed['val_metrics']['accuracy'])
            f1_scores.append(proposed['val_metrics']['macro_f1'])
            train_times.append(proposed['train_time'])
            
            attn = proposed['val_metrics']['attention_weights']
            tfidf_weights.append(attn['mean_tfidf_weight'])
            codebert_weights.append(attn['mean_codebert_weight'])
        
        if not tasks:
            logger.warning("No task results found")
            return
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 1. Performance metrics
        x = np.arange(len(tasks))
        width = 0.35
        
        bars1 = axes[0, 0].bar(x - width/2, accuracies, width, label='Accuracy', 
                              color='steelblue', edgecolor='black')
        bars2 = axes[0, 0].bar(x + width/2, f1_scores, width, label='Macro F1',
                              color='coral', edgecolor='black')
        
        axes[0, 0].set_ylabel('Score')
        axes[0, 0].set_title('Performance Metrics by Task')
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels(tasks)
        axes[0, 0].legend()
        axes[0, 0].set_ylim([0, 1.0])
        axes[0, 0].grid(axis='y', alpha=0.3)
        
        # Add value labels
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                axes[0, 0].text(bar.get_x() + bar.get_width()/2., height,
                               f'{height:.3f}',
                               ha='center', va='bottom', fontsize=8)
        
        # 2. Training time
        bars = axes[0, 1].bar(tasks, [t/60 for t in train_times], 
                             color='mediumseagreen', edgecolor='black')
        axes[0, 1].set_ylabel('Time (minutes)')
        axes[0, 1].set_title('Training Time by Task')
        axes[0, 1].grid(axis='y', alpha=0.3)
        
        for bar, time in zip(bars, train_times):
            height = bar.get_height()
            axes[0, 1].text(bar.get_x() + bar.get_width()/2., height,
                           f'{time/60:.1f}m',
                           ha='center', va='bottom', fontsize=8)
        
        # 3. Attention weights comparison
        bars1 = axes[1, 0].bar(x - width/2, tfidf_weights, width, 
                              label='TF-IDF Weight', color='#E8F5E9', edgecolor='black')
        bars2 = axes[1, 0].bar(x + width/2, codebert_weights, width,
                              label='CodeBERT Weight', color='#F3E5F5', edgecolor='black')
        
        axes[1, 0].set_ylabel('Attention Weight')
        axes[1, 0].set_title('Learned Attention Weights by Task')
        axes[1, 0].set_xticks(x)
        axes[1, 0].set_xticklabels(tasks)
        axes[1, 0].legend()
        axes[1, 0].set_ylim([0, 1.0])
        axes[1, 0].grid(axis='y', alpha=0.3)
        
        # Add value labels
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                axes[1, 0].text(bar.get_x() + bar.get_width()/2., height,
                               f'{height:.3f}',
                               ha='center', va='bottom', fontsize=8)
        
        # 4. Stacked attention weights
        axes[1, 1].bar(tasks, tfidf_weights, label='TF-IDF', 
                      color='#4CAF50', edgecolor='black')
        axes[1, 1].bar(tasks, codebert_weights, bottom=tfidf_weights,
                      label='CodeBERT', color='#9C27B0', edgecolor='black')
        
        axes[1, 1].set_ylabel('Weight Proportion')
        axes[1, 1].set_title('Attention Weight Distribution (Stacked)')
        axes[1, 1].legend()
        axes[1, 1].set_ylim([0, 1.0])
        axes[1, 1].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        output_file = self.plots_dir / 'multi_task_comparison.pdf'
        plt.savefig(output_file, format='pdf', bbox_inches='tight')
        plt.close()
        
        logger.info(f"✓ Multi-task comparison saved to {output_file}")
    
    def plot_attention_insight(self):
        """Create attention mechanism insight visualization"""
        if not self.results or 'results' not in self.results:
            logger.warning("No multi-task results available")
            return
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        tasks = []
        tfidf_weights = []
        codebert_weights = []
        accuracies = []
        
        for task_name, task_data in self.results['results'].items():
            if 'proposed' not in task_data:
                continue
            
            proposed = task_data['proposed']
            tasks.append(task_name.replace('task_', 'Task ').upper())
            
            attn = proposed['val_metrics']['attention_weights']
            tfidf_weights.append(attn['mean_tfidf_weight'])
            codebert_weights.append(attn['mean_codebert_weight'])
            accuracies.append(proposed['val_metrics']['accuracy'])
        
        # Create scatter plot
        colors = plt.cm.viridis(np.linspace(0, 1, len(tasks)))
        
        for i, (task, tfidf, codebert, acc) in enumerate(zip(tasks, tfidf_weights, 
                                                               codebert_weights, accuracies)):
            ax.scatter(tfidf, codebert, s=acc*1000, c=[colors[i]], 
                      edgecolor='black', linewidth=2, alpha=0.7, label=task)
            ax.annotate(f'{task}\nAcc: {acc:.3f}', 
                       xy=(tfidf, codebert),
                       xytext=(10, 10), textcoords='offset points',
                       fontsize=10, fontweight='bold',
                       bbox=dict(boxstyle='round,pad=0.5', facecolor=colors[i], alpha=0.3))
        
        # Add diagonal line
        ax.plot([0, 1], [1, 0], 'k--', alpha=0.3, linewidth=2, label='Equal weights')
        
        ax.set_xlabel('TF-IDF Weight', fontsize=12, fontweight='bold')
        ax.set_ylabel('CodeBERT Weight', fontsize=12, fontweight='bold')
        ax.set_title('Attention Mechanism: Task-Specific Weight Learning\n(Bubble size = Accuracy)', 
                    fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_xlim([-0.05, 1.05])
        ax.set_ylim([-0.05, 1.05])
        
        plt.tight_layout()
        output_file = self.plots_dir / 'attention_insight.pdf'
        plt.savefig(output_file, format='pdf', bbox_inches='tight')
        plt.close()
        
        logger.info(f"✓ Attention insight saved to {output_file}")
    
    def plot_method_diagram(self):
        """Create proposed method architecture diagram"""
        fig, ax = plt.subplots(figsize=(12, 8))
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis('off')
        
        # Title
        ax.text(5, 9.5, 'Proposed Method: Hybrid Ensemble with Attention Fusion',
               ha='center', va='center', fontsize=14, fontweight='bold')
        
        from matplotlib.patches import FancyBboxPatch
        
        # Input
        input_box = FancyBboxPatch((3.5, 8.5), 3, 0.6, boxstyle="round,pad=0.1",
                                   edgecolor='black', facecolor='lightblue', linewidth=2)
        ax.add_patch(input_box)
        ax.text(5, 8.8, 'Code Input', ha='center', va='center', fontsize=11, fontweight='bold')
        
        # Split into two branches
        ax.arrow(3, 8.3, -1, -0.8, head_width=0.15, head_length=0.1, fc='black', ec='black')
        ax.arrow(7, 8.3, 1, -0.8, head_width=0.15, head_length=0.1, fc='black', ec='black')
        
        # TF-IDF branch (left)
        tfidf_box = FancyBboxPatch((0.5, 6.5), 2.5, 0.8, boxstyle="round,pad=0.1",
                                   edgecolor='black', facecolor='#E8F5E9', linewidth=2)
        ax.add_patch(tfidf_box)
        ax.text(1.75, 6.9, 'TF-IDF', ha='center', va='center', fontsize=10, fontweight='bold')
        ax.text(1.75, 6.6, 'Vectorization', ha='center', va='center', fontsize=8)
        
        # CodeBERT branch (right)
        codebert_box = FancyBboxPatch((7, 6.5), 2.5, 0.8, boxstyle="round,pad=0.1",
                                     edgecolor='black', facecolor='#F3E5F5', linewidth=2)
        ax.add_patch(codebert_box)
        ax.text(8.25, 6.9, 'CodeBERT', ha='center', va='center', fontsize=10, fontweight='bold')
        ax.text(8.25, 6.6, 'Embeddings', ha='center', va='center', fontsize=8)
        
        # Arrows to projection
        ax.arrow(1.75, 6.4, 0, -0.8, head_width=0.15, head_length=0.1, fc='black', ec='black')
        ax.arrow(8.25, 6.4, 0, -0.8, head_width=0.15, head_length=0.1, fc='black', ec='black')
        
        # Projection layers
        proj_left = FancyBboxPatch((0.5, 4.7), 2.5, 0.6, boxstyle="round,pad=0.05",
                                   edgecolor='black', facecolor='#FFF4E6', linewidth=1.5)
        ax.add_patch(proj_left)
        ax.text(1.75, 5, 'Linear Projection', ha='center', va='center', fontsize=9)
        
        proj_right = FancyBboxPatch((7, 4.7), 2.5, 0.6, boxstyle="round,pad=0.05",
                                    edgecolor='black', facecolor='#FFF4E6', linewidth=1.5)
        ax.add_patch(proj_right)
        ax.text(8.25, 5, 'Linear Projection', ha='center', va='center', fontsize=9)
        
        # Arrows to attention
        ax.arrow(2.5, 4.6, 1.5, -0.8, head_width=0.15, head_length=0.1, fc='black', ec='black')
        ax.arrow(7.5, 4.6, -1.5, -0.8, head_width=0.15, head_length=0.1, fc='black', ec='black')
        
        # Attention mechanism
        attn_box = FancyBboxPatch((3.5, 2.8), 3, 1, boxstyle="round,pad=0.1",
                                  edgecolor='black', facecolor='#FFE0B2', linewidth=2)
        ax.add_patch(attn_box)
        ax.text(5, 3.5, 'Attention Mechanism', ha='center', va='center', 
               fontsize=11, fontweight='bold')
        ax.text(5, 3.1, 'Learn weights: a1, a2', ha='center', va='center', fontsize=9)
        
        # Arrow to fusion
        ax.arrow(5, 2.7, 0, -0.5, head_width=0.15, head_length=0.1, fc='black', ec='black')
        
        # Fusion
        fusion_box = FancyBboxPatch((3.5, 1.5), 3, 0.6, boxstyle="round,pad=0.1",
                                    edgecolor='black', facecolor='#E1F5FE', linewidth=2)
        ax.add_patch(fusion_box)
        ax.text(5, 1.8, 'Weighted Fusion: a1*TF-IDF + a2*CodeBERT',
               ha='center', va='center', fontsize=9)
        
        # Arrow to classifier
        ax.arrow(5, 1.4, 0, -0.4, head_width=0.15, head_length=0.1, fc='black', ec='black')
        
        # Classifier
        class_box = FancyBboxPatch((3.5, 0.3), 3, 0.6, boxstyle="round,pad=0.1",
                                   edgecolor='black', facecolor='#FFEBEE', linewidth=2)
        ax.add_patch(class_box)
        ax.text(5, 0.6, 'Classification Head', ha='center', va='center',
               fontsize=10, fontweight='bold')
        
        plt.tight_layout()
        output_file = self.plots_dir / 'proposed_method_diagram.pdf'
        plt.savefig(output_file, format='pdf', bbox_inches='tight')
        plt.close()
        
        logger.info(f"✓ Method diagram saved to {output_file}")
    
    def plot_learning_curve(self):
        """
        Generate a bar plot for final accuracy per task (substitute for full learning curve).
        """
        if self.results is None or "results" not in self.results:
            logger.warning("No results found. Skipping learning curve plot.")
            return

        tasks = []
        accuracies = []
        val_accuracies = []

        for task_name, task_data in self.results["results"].items():
            if "proposed" not in task_data:
                continue
            tasks.append(task_name.replace("task_", "Task ").upper())
            accuracies.append(task_data["proposed"]["val_metrics"]["accuracy"])
            val_accuracies.append(task_data["proposed"]["val_metrics"]["accuracy"])  # same as accuracy

        x = np.arange(len(tasks))
        width = 0.35

        fig, ax = plt.subplots(figsize=(8, 5))
        bars1 = ax.bar(x - width/2, accuracies, width, label="Accuracy", color='steelblue', edgecolor='black')
        bars2 = ax.bar(x + width/2, val_accuracies, width, label="Accuracy (Validation)", color='coral', edgecolor='black')

        ax.set_ylabel("Accuracy")
        ax.set_xlabel("Tasks")
        ax.set_title("Accuracy per Task (Substitute Learning Curve)")
        ax.set_xticks(x)
        ax.set_xticklabels(tasks)
        ax.set_ylim([0, 1.0])
        ax.legend()
        ax.grid(axis='y', alpha=0.3)

        # Add value labels
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height, f"{height:.3f}",
                        ha='center', va='bottom', fontsize=8)

        output_file = self.plots_dir / "learning_curve.pdf"
        plt.tight_layout()
        plt.savefig(output_file, format='pdf', bbox_inches='tight')
        plt.close()

        logger.info(f"✓ Learning curve (per-task) saved to {output_file}")


    def plot_confusion_matrices(self, pred_files=None):
        """
        Generate confusion matrices from separate prediction files.

        Args:
            pred_files (dict): mapping of task_name -> prediction file, e.g.,
                               {"task_A": "task_A_predictions.json"}
        """
        if pred_files is None:
            logger.warning("No prediction files provided. Skipping confusion matrices.")
            return

        for task_name, pred_file in pred_files.items():
            filepath = self.experiment_dir / pred_file
            if not filepath.exists():
                logger.warning(f"Prediction file not found: {pred_file}")
                continue

            with open(filepath, "r") as f:
                pred_data = json.load(f)

            if "y_true" not in pred_data or "y_pred" not in pred_data:
                logger.warning(f"No y_true/y_pred in {pred_file}")
                continue

            y_true = pred_data["y_true"]
            y_pred = pred_data["y_pred"]

            labels = sorted(list(set(y_true) | set(y_pred)))

            cm = pd.crosstab(pd.Series(y_true, name='Actual'),
                             pd.Series(y_pred, name='Predicted'),
                             dropna=False)

            plt.figure(figsize=(7, 6))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                        cbar=False, linewidths=.5, linecolor='black')
            plt.title(f"Confusion Matrix: {task_name.replace('task_', 'Task ').upper()}")
            plt.ylabel("Actual")
            plt.xlabel("Predicted")

            output_file = self.plots_dir / f"{task_name}_confusion_matrix.pdf"
            plt.savefig(output_file, format='pdf', bbox_inches='tight')
            plt.close()

            logger.info(f"✓ Confusion matrix saved to {output_file}")


    def generate_summary_table(self):
        """Generate LaTeX summary table"""
        if not self.results or 'results' not in self.results:
            logger.warning("No multi-task results available")
            return
        
        table_lines = []
        table_lines.append("\\begin{table}[h]")
        table_lines.append("\\centering")
        table_lines.append("\\caption{Multi-Task Performance Summary}")
        table_lines.append("\\label{tab:multitask_summary}")
        table_lines.append("\\begin{tabular}{l|cc|cc|c}")
        table_lines.append("\\hline")
        table_lines.append("Task & Accuracy & Macro F1 & TF-IDF Weight & CodeBERT Weight & Time \\\\")
        table_lines.append("\\hline")
        
        for task_name, task_data in sorted(self.results['results'].items()):
            if 'proposed' not in task_data:
                continue
            
            proposed = task_data['proposed']
            task_label = task_name.replace('task_', 'Task ').upper()
            acc = proposed['val_metrics']['accuracy']
            f1 = proposed['val_metrics']['macro_f1']
            tfidf_w = proposed['val_metrics']['attention_weights']['mean_tfidf_weight']
            codebert_w = proposed['val_metrics']['attention_weights']['mean_codebert_weight']
            time = proposed['train_time']
            time_str = f"{time/60:.1f}m"
            
            table_lines.append(
                f"{task_label} & {acc:.4f} & {f1:.4f} & {tfidf_w:.4f} & "
                f"{codebert_w:.4f} & {time_str} \\\\"
            )
        
        table_lines.append("\\hline")
        table_lines.append("\\end{tabular}")
        table_lines.append("\\end{table}")
        
        # Save to file
        table_file = self.plots_dir.parent / 'summary_table.tex'
        with open(table_file, 'w') as f:
            f.write('\n'.join(table_lines))
        
        logger.info(f"✓ LaTeX table saved to {table_file}")
        
        # Print to console
        logger.info("\n" + "="*80)
        logger.info("MULTI-TASK PERFORMANCE SUMMARY")
        logger.info("="*80)
        
        for task_name, task_data in sorted(self.results['results'].items()):
            if 'proposed' not in task_data:
                continue
            
            proposed = task_data['proposed']
            task_label = task_name.replace('task_', 'Task ').upper()
            
            logger.info(f"\n{task_label}:")
            logger.info(f"  Accuracy:      {proposed['val_metrics']['accuracy']:.4f}")
            logger.info(f"  Macro F1:      {proposed['val_metrics']['macro_f1']:.4f}")
            logger.info(f"  TF-IDF Wt:     {proposed['val_metrics']['attention_weights']['mean_tfidf_weight']:.4f}")
            logger.info(f"  CodeBERT Wt:   {proposed['val_metrics']['attention_weights']['mean_codebert_weight']:.4f}")
            logger.info(f"  Training Time: {proposed['train_time']/60:.1f} minutes")
        
        logger.info("="*80)
    
    def generate_all_plots(self):
        logger.info("=" * 70)
        logger.info("GENERATING ALL PLOTS AND VISUALIZATIONS")
        logger.info("=" * 70)

        self.plot_method_diagram()
        self.plot_task_comparison()
        self.plot_attention_insight()
        self.plot_learning_curve()
        self.plot_confusion_matrices()
        self.generate_summary_table()

        logger.info("\n" + "=" * 70)
        logger.info("ALL PLOTS GENERATED!")
        logger.info("=" * 70)

    
    def generate_plots_for_all_tasks(self):
        """Automatically scan and generate plots for all result files"""
        
        # First, process the main multi-task results
        if self.load_results("all_tasks_results.json"):
            logger.info(f"\n{'='*70}")
            logger.info("PROCESSING: all_tasks_results.json")
            logger.info('='*70)
            self.generate_all_plots()
        
        # Then process individual task results if needed
        individual_tasks = ["task_A_results.json", "task_B_results.json", "task_C_results.json"]
        
        for task_file in individual_tasks:
            if self.load_results(task_file):
                logger.info(f"\n{'='*70}")
                logger.info(f"PROCESSING: {task_file}")
                logger.info('='*70)
                
                # For individual tasks, just log the metrics
                if 'proposed' in self.results:
                    proposed = self.results['proposed']
                    logger.info(f"\nTask: {proposed['task']}")
                    logger.info(f"  Accuracy:      {proposed['val_metrics']['accuracy']:.4f}")
                    logger.info(f"  Macro F1:      {proposed['val_metrics']['macro_f1']:.4f}")
                    logger.info(f"  Training Time: {proposed['train_time']/60:.1f} minutes")


def main():
    parser = argparse.ArgumentParser(description='Evaluate and visualize results')
    parser.add_argument('--experiment_dir', type=str, default='./multi_task_results',
                       help='Directory containing experiment results')
    
    args = parser.parse_args()
    
    # Create evaluator
    evaluator = ResultsEvaluator(args.experiment_dir)
    
    # Generate all plots
    evaluator.generate_plots_for_all_tasks()


if __name__ == "__main__":
    main()