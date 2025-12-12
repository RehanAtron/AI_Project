"""
Multi-Task Training for All Tasks
Trains models on all three tasks with large-scale data support
"""

import argparse
import logging
import json
import time
from pathlib import Path
import pandas as pd
import numpy as np
from tqdm import tqdm
import gc

from data_loader import DataLoader
from preprocess import MinimalPreprocessor
from baseline_a import TFIDFLogisticRegressionBaseline
from model_proposed import HybridEnsembleModel

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class MultiTaskTrainer:
    """
    Handles training across all tasks with large-scale data
    """
    
    def __init__(self, data_dir, output_dir, use_gpu=False):
        """
        Initialize multi-task trainer
        
        Args:
            data_dir: Root directory containing all task data
            output_dir: Output directory for models and results
            use_gpu: Whether to use GPU
        """
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.use_gpu = use_gpu
        
        logger.info("Initialized Multi-Task Trainer")
        logger.info(f"Data directory: {data_dir}")
        logger.info(f"Output directory: {output_dir}")
        logger.info(f"GPU: {'Enabled' if use_gpu else 'Disabled'}")
    
    def load_task_data(self, task, sample_fraction=1.0, max_samples=None):
        """
        Load data for a specific task with sampling support
        
        Args:
            task: Task identifier (A, B, C)
            sample_fraction: Fraction of data to use (0.0-1.0)
            max_samples: Maximum number of samples (None = all)
            
        Returns:
            train_df, val_df
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"Loading Task {task} data...")
        logger.info(f"{'='*60}")
        
        loader = DataLoader(data_dir=self.data_dir, task=task)
        
        # Load full data
        train_df = loader.load_train_data()
        
        logger.info(f"Loaded {len(train_df)} samples")
        
        # Sample if requested
        if sample_fraction < 1.0 or max_samples is not None:
            if max_samples:
                n_samples = min(max_samples, len(train_df))
            else:
                n_samples = int(len(train_df) * sample_fraction)
            
            # Stratified sampling
            train_df = train_df.groupby('label', group_keys=False).apply(
                lambda x: x.sample(frac=n_samples/len(train_df), random_state=42)
            ).reset_index(drop=True)
            
            logger.info(f"Sampled to {len(train_df)} samples")
        
        # Preprocess
        preprocessor = MinimalPreprocessor()
        train_df = preprocessor.preprocess_dataframe(train_df)
        
        # Split
        train_split, val_split = loader.get_train_val_split(train_df, val_size=0.1)
        
        logger.info(f"Final: {len(train_split)} train, {len(val_split)} val")
        logger.info(f"Label distribution:")
        logger.info(train_split['label'].value_counts().sort_index())
        
        return train_split, val_split, loader
    
    def train_baseline_a_large_scale(self, task, train_df, val_df):
        """
        Train Baseline A with large-scale data optimizations
        """
        logger.info(f"\nTraining Baseline A on Task {task}...")
        logger.info(f"Training samples: {len(train_df)}")
        
        start_time = time.time()
        
        # Initialize with optimized parameters for large data
        model = TFIDFLogisticRegressionBaseline(
            max_features=15000,  # Increased for large data
            ngram_range=(1, 2),
            C=1.0,
            class_weight='balanced'
        )
        
        # Train with progress tracking
        logger.info("Fitting TF-IDF vectorizer...")
        model.fit(train_df['code'], train_df['label'])
        
        train_time = time.time() - start_time
        
        # Evaluate
        logger.info("Evaluating...")
        train_metrics = model.evaluate(train_df['code'], train_df['label'])
        val_metrics = model.evaluate(val_df['code'], val_df['label'])
        
        # Save
        model_dir = self.output_dir / f'task_{task}' / 'baseline_A'
        model.save(model_dir)
        
        results = {
            'task': task,
            'model': 'Baseline A',
            'train_samples': len(train_df),
            'val_samples': len(val_df),
            'train_time': train_time,
            'train_metrics': train_metrics,
            'val_metrics': val_metrics
        }
        
        logger.info(f"✓ Task {task} Baseline A completed")
        logger.info(f"  Time: {train_time/60:.2f} minutes")
        logger.info(f"  Val F1: {val_metrics['macro_f1']:.4f}")
        
        return results
    
    def train_proposed_large_scale(self, task, train_df, val_df, 
                                   batch_size=32, num_epochs=5, 
                                   use_subset_for_codebert=True):
        """
        Train proposed method with large-scale optimizations
        
        Args:
            use_subset_for_codebert: If True, uses subset for CodeBERT embedding
                                     extraction to save memory
        """
        logger.info(f"\nTraining Proposed Method on Task {task}...")
        logger.info(f"Training samples: {len(train_df)}")
        
        # For very large datasets, we can:
        # 1. Use incremental TF-IDF fitting
        # 2. Extract CodeBERT embeddings in batches and cache
        # 3. Train fusion model with cached features
        
        start_time = time.time()
        
        # Initialize model
        device = 'cuda' if self.use_gpu else 'cpu'
        num_classes = train_df['label'].nunique()
        
        model = HybridEnsembleModel(
            num_labels=num_classes,
            max_features=10000,  # Slightly more features
            max_length=256,
            hidden_dim=384,      # Larger hidden dim
            learning_rate=5e-5,  # Lower LR for stability
            batch_size=batch_size,
            num_epochs=num_epochs,
            dropout=0.4,         # More dropout
            device=device
        )
        
        # For extremely large datasets (>100K), subsample for CodeBERT
        if use_subset_for_codebert and len(train_df) > 100000:
            logger.info("Using stratified subset for CodeBERT embedding extraction...")
            # Use 50K samples max for CodeBERT to save memory
            codebert_train_df = train_df.groupby('label', group_keys=False).apply(
                lambda x: x.sample(min(len(x), 50000 // train_df['label'].nunique()), 
                                 random_state=42)
            ).reset_index(drop=True)
            codebert_val_df = val_df
            logger.info(f"CodeBERT subset: {len(codebert_train_df)} samples")
        else:
            codebert_train_df = train_df
            codebert_val_df = val_df
        
        # Train
        logger.info("Training with memory optimization...")
        model.fit(codebert_train_df, codebert_val_df)
        
        train_time = time.time() - start_time
        
        # Evaluate on full validation set
        logger.info("Evaluating on validation set...")
        val_metrics, val_preds, attn_weights = model.evaluate(
            val_df['code'], val_df['label']
        )
        
        # Save
        model_dir = self.output_dir / f'task_{task}' / 'proposed'
        model.save(model_dir)
        
        results = {
            'task': task,
            'model': 'Proposed',
            'train_samples': len(train_df),
            'val_samples': len(val_df),
            'train_time': train_time,
            'val_metrics': val_metrics,
            'attention_analysis': {
                'mean_tfidf_weight': float(attn_weights[:, 0].mean()),
                'mean_codebert_weight': float(attn_weights[:, 1].mean())
            }
        }
        
        logger.info(f"✓ Task {task} Proposed Method completed")
        logger.info(f"  Time: {train_time/60:.2f} minutes")
        logger.info(f"  Val F1: {val_metrics['macro_f1']:.4f}")
        
        # Clean up memory
        del model
        gc.collect()
        if self.use_gpu:
            import torch
            torch.cuda.empty_cache()
        
        return results
    
    def train_all_tasks(self, tasks=['A', 'B', 'C'], 
                       models=['baseline_A', 'proposed'],
                       sample_fraction=1.0,
                       max_samples_per_task=None,
                       batch_size=32,
                       num_epochs=5):
        """
        Train on all tasks
        
        Args:
            tasks: List of tasks to train on
            models: List of models to train ('baseline_A', 'proposed')
            sample_fraction: Fraction of data to use per task
            max_samples_per_task: Max samples per task (None = all)
            batch_size: Batch size for proposed method
            num_epochs: Epochs for proposed method
        """
        logger.info("\n" + "=" * 70)
        logger.info("MULTI-TASK TRAINING")
        logger.info("=" * 70)
        logger.info(f"Tasks: {tasks}")
        logger.info(f"Models: {models}")
        logger.info(f"Sample fraction: {sample_fraction}")
        logger.info(f"Max samples per task: {max_samples_per_task}")
        
        all_results = {}
        total_start_time = time.time()
        
        for task in tasks:
            logger.info(f"\n\n{'#'*70}")
            logger.info(f"# TASK {task}")
            logger.info(f"{'#'*70}")
            
            task_results = {}
            
            try:
                # Load data
                train_df, val_df, loader = self.load_task_data(
                    task, 
                    sample_fraction=sample_fraction,
                    max_samples=max_samples_per_task
                )
                
                # Train Baseline A
                if 'baseline_A' in models:
                    try:
                        results_a = self.train_baseline_a_large_scale(
                            task, train_df, val_df
                        )
                        task_results['baseline_A'] = results_a
                    except Exception as e:
                        logger.error(f"Baseline A failed for task {task}: {e}")
                
                # Train Proposed
                if 'proposed' in models:
                    try:
                        results_proposed = self.train_proposed_large_scale(
                            task, train_df, val_df,
                            batch_size=batch_size,
                            num_epochs=num_epochs,
                            use_subset_for_codebert=(len(train_df) > 100000)
                        )
                        task_results['proposed'] = results_proposed
                    except Exception as e:
                        logger.error(f"Proposed method failed for task {task}: {e}")
                
                all_results[f'task_{task}'] = task_results
                
                # Save intermediate results
                results_file = self.output_dir / f'task_{task}_results.json'
                with open(results_file, 'w') as f:
                    json.dump(task_results, f, indent=2)
                
                logger.info(f"\n✓ Task {task} completed")
                
            except Exception as e:
                logger.error(f"Task {task} failed: {e}")
                all_results[f'task_{task}'] = {'error': str(e)}
        
        total_time = time.time() - total_start_time
        
        # Save final results
        final_results = {
            'total_time': total_time,
            'tasks_completed': len(all_results),
            'results': all_results
        }
        
        final_file = self.output_dir / 'all_tasks_results.json'
        with open(final_file, 'w') as f:
            json.dump(final_results, f, indent=2)
        
        # Print summary
        self.print_summary(all_results, total_time)
        
        return final_results
    
    def print_summary(self, results, total_time):
        """Print training summary"""
        logger.info("\n\n" + "=" * 70)
        logger.info("TRAINING SUMMARY")
        logger.info("=" * 70)
        
        logger.info(f"\nTotal time: {total_time/3600:.2f} hours")
        
        for task_key, task_results in results.items():
            if 'error' in task_results:
                logger.info(f"\n{task_key}: FAILED - {task_results['error']}")
                continue
            
            logger.info(f"\n{task_key}:")
            
            if 'baseline_A' in task_results:
                res = task_results['baseline_A']
                logger.info(f"  Baseline A:")
                logger.info(f"    Samples: {res['train_samples']}")
                logger.info(f"    Time: {res['train_time']/60:.2f} min")
                logger.info(f"    Val F1: {res['val_metrics']['macro_f1']:.4f}")
            
            if 'proposed' in task_results:
                res = task_results['proposed']
                logger.info(f"  Proposed:")
                logger.info(f"    Samples: {res['train_samples']}")
                logger.info(f"    Time: {res['train_time']/60:.2f} min")
                logger.info(f"    Val F1: {res['val_metrics']['macro_f1']:.4f}")
                
                if 'baseline_A' in task_results:
                    base_f1 = task_results['baseline_A']['val_metrics']['macro_f1']
                    prop_f1 = res['val_metrics']['macro_f1']
                    improvement = ((prop_f1 - base_f1) / base_f1) * 100
                    logger.info(f"    Improvement: {improvement:+.2f}%")
        
        logger.info("\n" + "=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description='Train on all tasks with large-scale data support'
    )
    parser.add_argument('--tasks', type=str, nargs='+', default=['A', 'B', 'C'],
                       choices=['A', 'B', 'C'],
                       help='Tasks to train on (default: all)')
    parser.add_argument('--models', type=str, nargs='+', 
                       default=['baseline_A', 'proposed'],
                       choices=['baseline_A', 'proposed'],
                       help='Models to train')
    parser.add_argument('--data_dir', type=str, default='.',
                       help='Root directory containing all task data')
    parser.add_argument('--output_dir', type=str, default='./multi_task_results',
                       help='Output directory for all results')
    parser.add_argument('--gpu', action='store_true',
                       help='Use GPU if available')
    parser.add_argument('--sample_fraction', type=float, default=1.0,
                       help='Fraction of data to use (0.0-1.0, default: 1.0 = all)')
    parser.add_argument('--max_samples', type=int, default=None,
                       help='Maximum samples per task (default: None = all)')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for proposed method')
    parser.add_argument('--num_epochs', type=int, default=5,
                       help='Number of epochs for proposed method')
    
    args = parser.parse_args()
    
    # Validate sample_fraction
    if not 0.0 < args.sample_fraction <= 1.0:
        raise ValueError("sample_fraction must be between 0.0 and 1.0")
    
    # Create trainer
    trainer = MultiTaskTrainer(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        use_gpu=args.gpu
    )
    
    # Run training
    results = trainer.train_all_tasks(
        tasks=args.tasks,
        models=args.models,
        sample_fraction=args.sample_fraction,
        max_samples_per_task=args.max_samples,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs
    )
    
    logger.info("\n" + "=" * 70)
    logger.info("ALL TASKS COMPLETED!")
    logger.info("=" * 70)
    logger.info(f"\nResults saved in: {args.output_dir}")
    logger.info("\nNext steps:")
    logger.info("  1. Review results: cat multi_task_results/all_tasks_results.json")
    logger.info("  2. Generate visualizations for each task")
    logger.info("  3. Create comparative analysis across tasks")


if __name__ == "__main__":
    main()