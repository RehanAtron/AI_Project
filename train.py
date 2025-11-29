"""
Training Script
Main script to train baseline models
"""

import argparse
import logging
from pathlib import Path
import json
import time

from data_loader import DataLoader
from preprocess import CodePreprocessor, MinimalPreprocessor
from baseline_a import TFIDFLogisticRegressionBaseline
from baseline_b import CodeBERTBaseline

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def train_baseline_a(task: str, data_dir: str, output_dir: str,
                     train_file: str = None):
    """
    Train Baseline A: TF-IDF + Logistic Regression
    
    Args:
        task: Task identifier (A, B, or C)
        data_dir: Root data directory
        output_dir: Output directory for model
        train_file: Optional path to training file
        val_file: Optional path to validation file
    """
    logger.info("=" * 60)
    logger.info("Training Baseline A: TF-IDF + Logistic Regression")
    logger.info("=" * 60)
    
    # Load data
    loader = DataLoader(data_dir=data_dir, task=task)
    
    if train_file:
        train_df = loader.load_train_data(train_file)
    else:
        train_df = loader.load_train_data()

    # If no separate validation file, split training data
    logger.info("Creating train/validation split from training data...")
    train_df, val_df = loader.get_train_val_split(train_df, val_size=0.2)

    # Preprocess
    logger.info("Preprocessing data...")
    preprocessor = CodePreprocessor(
        remove_comments=False,  # Keep comments for this baseline
        remove_extra_whitespace=True,
        lowercase=False
    )

    train_df = preprocessor.preprocess_dataframe(train_df)
    val_df = preprocessor.preprocess_dataframe(val_df)

    # Get statistics
    preprocessor.get_code_statistics(train_df)
    
    # Initialize model
    model = TFIDFLogisticRegressionBaseline(
        max_features=10000,
        ngram_range=(1, 2),
        max_iter=1000,
        C=1.0
    )
    
    # Train
    start_time = time.time()
    model.fit(train_df['code'], train_df['label'])
    train_time = time.time() - start_time
    
    logger.info(f"Training time: {train_time:.2f} seconds")
    
    # Evaluate
    train_metrics = model.evaluate(train_df['code'], train_df['label'])
    val_metrics = model.evaluate(val_df['code'], val_df['label'])
    
    # Save model
    model_dir = Path(output_dir) / "baseline_A"
    model.save(model_dir)
    
    # Save metrics
    metrics = {
        'task': task,
        'model': 'TF-IDF + Logistic Regression',
        'train_samples': len(train_df),
        'val_samples': len(val_df),
        'train_time': train_time,
        'train_metrics': train_metrics,
        'val_metrics': val_metrics,
        'hyperparameters': {
            'max_features': model.max_features,
            'ngram_range': model.ngram_range,
            'C': model.C
        }
    }
    
    metrics_path = model_dir / "metrics.json"
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    logger.info(f"Model and metrics saved to {model_dir}")
    logger.info("Baseline A training complete!")
    
    return metrics


def train_baseline_b(task: str, data_dir: str, output_dir: str,
                     train_file: str = None,
                     num_epochs: int = 3, batch_size: int = 16):
    """
    Train Baseline B: CodeBERT Fine-tuning
    
    Args:
        task: Task identifier (A, B, or C)
        data_dir: Root data directory
        output_dir: Output directory for model
        train_file: Optional path to training file
        val_file: Optional path to validation file
        num_epochs: Number of training epochs
        batch_size: Batch size
    """
    logger.info("=" * 60)
    logger.info("Training Baseline B: CodeBERT Fine-tuning")
    logger.info("=" * 60)
    
    # Load data
    loader = DataLoader(data_dir=data_dir, task=task)
    num_labels = loader.get_num_classes()
    
    if train_file:
        train_df = loader.load_train_data(train_file)
    else:
        train_df = loader.load_train_data()

    # Always split training data to create a validation set
    logger.info("Splitting training data into train/validation sets...")
    train_df, val_df = loader.get_train_val_split(train_df, val_size=0.2)
    
    # Minimal preprocessing for CodeBERT
    logger.info("Preprocessing data...")
    preprocessor = MinimalPreprocessor()
    
    train_df = preprocessor.preprocess_dataframe(train_df)
    val_df = preprocessor.preprocess_dataframe(val_df)
    
    # Initialize model
    model = CodeBERTBaseline(
        num_labels=num_labels,
        max_length=256,
        learning_rate=2e-5,
        batch_size=batch_size,
        num_epochs=num_epochs
    )
    
    # Train
    model_dir = Path(output_dir) / "baseline_B"
    start_time = time.time()
    model.fit(train_df, val_df, output_dir=str(model_dir))
    train_time = time.time() - start_time
    
    logger.info(f"Training time: {train_time:.2f} seconds")
    
    # Save model
    model.save(str(model_dir))
    
    # Evaluate
    val_metrics = model.evaluate(val_df['code'], val_df['label'])
    
    # Save metrics
    metrics = {
        'task': task,
        'model': 'CodeBERT Fine-tuning',
        'train_samples': len(train_df),
        'val_samples': len(val_df),
        'train_time': train_time,
        'val_metrics': val_metrics,
        'hyperparameters': {
            'max_length': model.max_length,
            'learning_rate': model.learning_rate,
            'batch_size': model.batch_size,
            'num_epochs': model.num_epochs
        }
    }
    
    metrics_path = model_dir / "metrics.json"
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    logger.info(f"Model and metrics saved to {model_dir}")
    logger.info("Baseline B training complete!")
    
    return metrics


def main():
    parser = argparse.ArgumentParser(description='Train baseline models')
    parser.add_argument('--task', type=str, required=True, choices=['A', 'B', 'C'],
                       help='Task to train on (A, B, or C)')
    parser.add_argument('--baseline', type=str, required=True, choices=['A', 'B', 'both'],
                       help='Which baseline to train (A, B, or both)')
    parser.add_argument('--data_dir', type=str, default='.',
                       help='Root directory containing task data')
    parser.add_argument('--output_dir', type=str, default='./models',
                       help='Output directory for trained models')
    parser.add_argument('--train_file', type=str, default=None,
                       help='Optional: path to training parquet file')
    # Validation files are not provided externally; split from training data
    parser.add_argument('--epochs', type=int, default=3,
                       help='Number of epochs for CodeBERT (Baseline B)')
    parser.add_argument('--batch_size', type=int, default=16,
                       help='Batch size for CodeBERT (Baseline B)')
    
    args = parser.parse_args()
    
    # Create output directory
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    # Train baselines
    if args.baseline in ['A', 'both']:
        logger.info("\nTraining Baseline A...")
        metrics_a = train_baseline_a(
            task=args.task,
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            train_file=args.train_file,
        )
    
    if args.baseline in ['B', 'both']:
        logger.info("\nTraining Baseline B...")
        metrics_b = train_baseline_b(
            task=args.task,
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            train_file=args.train_file,
            num_epochs=args.epochs,
            batch_size=args.batch_size
        )
    
    logger.info("\n" + "=" * 60)
    logger.info("All training complete!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
