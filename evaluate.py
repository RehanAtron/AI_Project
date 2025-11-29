"""
Evaluation Script
Evaluate trained models and generate predictions
"""

import argparse
import logging
from pathlib import Path
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report, 
    confusion_matrix,
    f1_score,
    accuracy_score,
    precision_recall_fscore_support
)
import seaborn as sns

from data_loader import DataLoader
from preprocess import CodePreprocessor, MinimalPreprocessor
from baseline_a import TFIDFLogisticRegressionBaseline
from baseline_b import CodeBERTBaseline

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def plot_confusion_matrix(y_true, y_pred, labels, output_path):
    """
    Plot and save confusion matrix
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        labels: Label names
        output_path: Path to save plot
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(output_path, format='pdf', dpi=300)
    plt.close()
    
    logger.info(f"Saved confusion matrix to {output_path}")


def plot_metrics_comparison(metrics_dict, output_path):
    """
    Plot comparison of metrics across models
    
    Args:
        metrics_dict: Dictionary of model names to metrics
        output_path: Path to save plot
    """
    models = list(metrics_dict.keys())
    accuracy = [metrics_dict[m]['accuracy'] for m in models]
    macro_f1 = [metrics_dict[m]['macro_f1'] for m in models]
    
    x = np.arange(len(models))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width/2, accuracy, width, label='Accuracy')
    ax.bar(x + width/2, macro_f1, width, label='Macro F1')
    
    ax.set_xlabel('Models')
    ax.set_ylabel('Score')
    ax.set_title('Model Performance Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()
    ax.set_ylim([0, 1.0])
    
    plt.tight_layout()
    plt.savefig(output_path, format='pdf', dpi=300)
    plt.close()
    
    logger.info(f"Saved metrics comparison to {output_path}")


def evaluate_baseline_a(task: str, model_dir: str, data_dir: str,
                       test_file: str = None, save_predictions: bool = True):
    """
    Evaluate Baseline A model
    
    Args:
        task: Task identifier
        model_dir: Directory containing trained model
        data_dir: Root data directory
        test_file: Optional test file path
        save_predictions: Whether to save predictions
    """
    logger.info("=" * 60)
    logger.info("Evaluating Baseline A: TF-IDF + Logistic Regression")
    logger.info("=" * 60)
    
    # Load data
    loader = DataLoader(data_dir=data_dir, task=task)
    
    test_df = loader.load_train_data()
    
    # Preprocess
    preprocessor = CodePreprocessor(
        remove_comments=False,
        remove_extra_whitespace=True,
        lowercase=False
    )
    test_df = preprocessor.preprocess_dataframe(test_df)
    
    # Load model
    model = TFIDFLogisticRegressionBaseline.load(model_dir)
    
    # Check if we have labels (validation set) or not (test set)
    has_labels = 'label' in test_df.columns
    
    if has_labels:
        # Evaluate
        metrics = model.evaluate(test_df['code'], test_df['label'])
        
        # Get predictions for plotting
        y_pred = model.predict(test_df['code'])
        y_true = test_df['label']
        
        # Plot confusion matrix
        plot_dir = Path(model_dir) / "plots"
        plot_dir.mkdir(exist_ok=True)
        
        label_names = [loader.id_to_label[str(i)] for i in range(loader.get_num_classes())]
        plot_confusion_matrix(
            y_true, y_pred, label_names,
            plot_dir / "confusion_matrix.pdf"
        )
        
        # Save detailed results
        results = {
            'metrics': metrics,
            'classification_report': classification_report(y_true, y_pred, output_dict=True)
        }
        
        results_path = Path(model_dir) / "evaluation_results.json"
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Evaluation results saved to {results_path}")
        
    else:
        # Just predict (for test set without labels)
        logger.info("No labels found, generating predictions only...")
        y_pred = model.predict(test_df['code'])
        
        if 'ID' in test_df.columns:
            ids = test_df['ID']
        else:
            ids = range(len(test_df))
        
        # Save predictions
        if save_predictions:
            pred_path = Path(model_dir) / "predictions.csv"
            loader.save_predictions(ids, y_pred, pred_path)
    
    return metrics if has_labels else None


def evaluate_baseline_b(task: str, model_dir: str, data_dir: str,
                       test_file: str = None, save_predictions: bool = True):
    """
    Evaluate Baseline B model
    
    Args:
        task: Task identifier
        model_dir: Directory containing trained model
        data_dir: Root data directory
        test_file: Optional test file path
        save_predictions: Whether to save predictions
    """
    logger.info("=" * 60)
    logger.info("Evaluating Baseline B: CodeBERT Fine-tuning")
    logger.info("=" * 60)
    
    # Load data
    loader = DataLoader(data_dir=data_dir, task=task)
    num_labels = loader.get_num_classes()
    
    if test_file:
        test_df = loader.load_train_data(test_file)
    else:
        test_df = loader.load_train_data()
    
    # Minimal preprocessing
    preprocessor = MinimalPreprocessor()
    test_df = preprocessor.preprocess_dataframe(test_df)
    
    # Load model
    model = CodeBERTBaseline.load(model_dir, num_labels)
    
    # Check if we have labels
    has_labels = 'label' in test_df.columns
    
    if has_labels:
        # Evaluate
        metrics = model.evaluate(test_df['code'], test_df['label'])
        
        # Get predictions for plotting
        y_pred = model.predict(test_df['code'])
        y_true = test_df['label']
        
        # Plot confusion matrix
        plot_dir = Path(model_dir) / "plots"
        plot_dir.mkdir(exist_ok=True)
        
        label_names = [loader.id_to_label[str(i)] for i in range(loader.get_num_classes())]
        plot_confusion_matrix(
            y_true, y_pred, label_names,
            plot_dir / "confusion_matrix.pdf"
        )
        
        # Save detailed results
        results = {
            'metrics': metrics,
            'classification_report': classification_report(y_true, y_pred, output_dict=True)
        }
        
        results_path = Path(model_dir) / "evaluation_results.json"
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Evaluation results saved to {results_path}")
        
    else:
        # Just predict
        logger.info("No labels found, generating predictions only...")
        y_pred = model.predict(test_df['code'])
        
        if 'ID' in test_df.columns:
            ids = test_df['ID']
        else:
            ids = range(len(test_df))
        
        # Save predictions
        if save_predictions:
            pred_path = Path(model_dir) / "predictions.csv"
            loader.save_predictions(ids, y_pred, pred_path)
    
    return metrics if has_labels else None


def compare_baselines(metrics_a, metrics_b, output_dir):
    """
    Compare two baselines and generate comparison plots
    
    Args:
        metrics_a: Metrics from Baseline A
        metrics_b: Metrics from Baseline B
        output_dir: Output directory for plots
    """
    logger.info("=" * 60)
    logger.info("Comparing Baselines")
    logger.info("=" * 60)
    
    # Create comparison dictionary
    comparison = {
        'TF-IDF + LogReg': {
            'accuracy': metrics_a.get('eval_accuracy', metrics_a.get('accuracy', 0)),
            'macro_f1': metrics_a.get('eval_macro_f1', metrics_a.get('macro_f1', 0))
        },
        'CodeBERT': {
            'accuracy': metrics_b.get('eval_accuracy', metrics_b.get('accuracy', 0)),
            'macro_f1': metrics_b.get('eval_macro_f1', metrics_b.get('macro_f1', 0))
        }
    }
    
    # Create plots directory
    plot_dir = Path(output_dir) / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    
    # Plot comparison
    plot_metrics_comparison(comparison, plot_dir / "baseline_comparison.pdf")
    
    # Print comparison
    logger.info("\nBaseline Comparison:")
    logger.info("-" * 60)
    for model, metrics in comparison.items():
        logger.info(f"{model}:")
        logger.info(f"  Accuracy:  {metrics['accuracy']:.4f}")
        logger.info(f"  Macro F1:  {metrics['macro_f1']:.4f}")
        logger.info("-" * 60)


def main():
    parser = argparse.ArgumentParser(description='Evaluate baseline models')
    parser.add_argument('--task', type=str, default='A', choices=['A', 'B', 'C'],
                       help='Task to evaluate (default: A)')
    parser.add_argument('--baseline', type=str, default='both', choices=['A', 'B', 'both'],
                       help='Which baseline to evaluate (default: both)')
    parser.add_argument('--model_dir', type=str, default='./models',
                       help='Directory containing trained models')
    parser.add_argument('--data_dir', type=str, default='.',
                       help='Root directory containing task data')
    parser.add_argument('--test_file', type=str, default=None,
                       help='Optional: path to test parquet file')
    parser.add_argument('--save_predictions', action='store_true',
                       help='Save predictions to CSV')
    
    args = parser.parse_args()
    
    metrics_a = None
    metrics_b = None
    
    # Evaluate baselines
    if args.baseline in ['A', 'both']:
        logger.info("\nEvaluating Baseline A...")
        model_a_dir = Path(args.model_dir) / "baseline_A"
        metrics_a = evaluate_baseline_a(
            task=args.task,
            model_dir=str(model_a_dir),
            data_dir=args.data_dir,
            test_file=args.test_file,
            save_predictions=args.save_predictions
        )
    
    if args.baseline in ['B', 'both']:
        logger.info("\nEvaluating Baseline B...")
        model_b_dir = Path(args.model_dir) / "baseline_B"
        metrics_b = evaluate_baseline_b(
            task=args.task,
            model_dir=str(model_b_dir),
            data_dir=args.data_dir,
            test_file=args.test_file,
            save_predictions=args.save_predictions
        )
    
    # Compare if both evaluated
    if metrics_a and metrics_b and args.baseline == 'both':
        compare_baselines(metrics_a, metrics_b, args.model_dir)
    
    logger.info("\n" + "=" * 60)
    logger.info("Evaluation complete!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
