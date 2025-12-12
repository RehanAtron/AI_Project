"""
Experiment Runner
Runs comprehensive experiments comparing baselines with proposed method
"""

import argparse
import json
import logging
import time
from pathlib import Path
import pandas as pd
import numpy as np

from data_loader import DataLoader
from preprocess import MinimalPreprocessor
from baseline_a import TFIDFLogisticRegressionBaseline
from model_proposed import HybridEnsembleModel

try:
    from baseline_b import CodeBERTBaseline
    BASELINE_B_AVAILABLE = True
except:
    BASELINE_B_AVAILABLE = False
    logging.warning("Baseline B not available")

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ExperimentRunner:
    """
    Orchestrates experiments across all models
    """
    
    def __init__(self, task, data_dir, output_dir, use_gpu=False):
        """
        Initialize experiment runner
        
        Args:
            task: Task identifier (A, B, C)
            data_dir: Root data directory
            output_dir: Output directory for results
            use_gpu: Whether to use GPU
        """
        self.task = task
        self.data_dir = data_dir
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.use_gpu = use_gpu
        
        # Load data
        self.loader = DataLoader(data_dir=data_dir, task=task)
        self.num_classes = self.loader.get_num_classes()
        
        logger.info(f"Initialized Experiment Runner for Task {task}")
        logger.info(f"Number of classes: {self.num_classes}")
        logger.info(f"GPU: {'Enabled' if use_gpu else 'Disabled'}")
    
    def load_and_split_data(self, val_size=0.2):
        """Load and split data"""
        logger.info("Loading data...")
        
        train_df = self.loader.load_train_data()
        
        # Preprocess
        preprocessor = MinimalPreprocessor()
        train_df = preprocessor.preprocess_dataframe(train_df)
        
        # Split
        train_split, val_split = self.loader.get_train_val_split(
            train_df, val_size=val_size
        )
        
        logger.info(f"Data loaded: {len(train_split)} train, {len(val_split)} val")
        
        return train_split, val_split
    
    def run_baseline_a(self, train_df, val_df):
        """Run Baseline A experiments"""
        logger.info("=" * 70)
        logger.info("BASELINE A: TF-IDF + Logistic Regression")
        logger.info("=" * 70)
        
        start_time = time.time()
        
        # Initialize model
        model = TFIDFLogisticRegressionBaseline(
            max_features=10000,
            ngram_range=(1, 2),
            C=1.0
        )
        
        # Train
        logger.info("Training...")
        model.fit(train_df['code'], train_df['label'])
        train_time = time.time() - start_time
        
        # Evaluate on training set
        train_metrics = model.evaluate(train_df['code'], train_df['label'])
        
        # Evaluate on validation set
        val_metrics = model.evaluate(val_df['code'], val_df['label'])
        
        # Get predictions for analysis
        val_preds = model.predict(val_df['code'])
        
        # Save model
        model_dir = self.output_dir / 'baseline_A'
        model.save(model_dir)
        
        results = {
            'model': 'Baseline A (TF-IDF + LogReg)',
            'train_time': train_time,
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'hyperparameters': {
                'max_features': 10000,
                'ngram_range': '(1, 2)',
                'C': 1.0
            }
        }
        
        logger.info(f"Baseline A completed in {train_time:.2f}s")
        logger.info(f"Val Accuracy: {val_metrics['accuracy']:.4f}")
        logger.info(f"Val Macro F1: {val_metrics['macro_f1']:.4f}")
        
        return results, val_preds
    
    def run_proposed_method(self, train_df, val_df):
        """Run proposed method experiments"""
        logger.info("=" * 70)
        logger.info("PROPOSED METHOD: Hybrid Ensemble with Attention Fusion")
        logger.info("=" * 70)
        
        start_time = time.time()
        
        # Initialize model
        device = 'cuda' if self.use_gpu else 'cpu'
        model = HybridEnsembleModel(
            num_labels=self.num_classes,
            max_features=5000,
            max_length=256,
            hidden_dim=256,
            learning_rate=1e-4,
            batch_size=16,
            num_epochs=10,
            dropout=0.3,
            device=device
        )
        
        # Train
        logger.info("Training...")
        model.fit(train_df, val_df)
        train_time = time.time() - start_time
        
        # Evaluate
        val_metrics, val_preds, attn_weights = model.evaluate(
            val_df['code'], val_df['label']
        )
        
        # Save model
        model_dir = self.output_dir / 'proposed'
        model.save(model_dir)
        
        results = {
            'model': 'Proposed (Hybrid Ensemble)',
            'train_time': train_time,
            'val_metrics': val_metrics,
            'training_curves': {
                'train_losses': model.train_losses,
                'val_losses': model.val_losses,
                'train_accs': model.train_accs,
                'val_accs': model.val_accs
            },
            'hyperparameters': {
                'max_features': 5000,
                'max_length': 256,
                'hidden_dim': 256,
                'learning_rate': 1e-4,
                'batch_size': 16,
                'num_epochs': 10,
                'dropout': 0.3
            }
        }
        
        logger.info(f"Proposed method completed in {train_time:.2f}s")
        logger.info(f"Val Accuracy: {val_metrics['accuracy']:.4f}")
        logger.info(f"Val Macro F1: {val_metrics['macro_f1']:.4f}")
        
        return results, val_preds, attn_weights
    
    def run_all_experiments(self):
        """Run all experiments"""
        logger.info("\n" + "=" * 70)
        logger.info("RUNNING COMPREHENSIVE EXPERIMENTS")
        logger.info("=" * 70 + "\n")
        
        # Load data
        train_df, val_df = self.load_and_split_data()
        
        # Store results
        all_results = {
            'task': self.task,
            'num_classes': self.num_classes,
            'train_samples': len(train_df),
            'val_samples': len(val_df),
            'models': {}
        }
        
        # Run Baseline A
        try:
            baseline_a_results, baseline_a_preds = self.run_baseline_a(train_df, val_df)
            all_results['models']['baseline_A'] = baseline_a_results
        except Exception as e:
            logger.error(f"Baseline A failed: {e}")
            baseline_a_results = None
            baseline_a_preds = None
        
        # Run Proposed Method
        try:
            proposed_results, proposed_preds, attn_weights = self.run_proposed_method(
                train_df, val_df
            )
            all_results['models']['proposed'] = proposed_results
            
            # Save attention weights analysis
            attn_analysis = {
                'mean_tfidf_weight': float(attn_weights[:, 0].mean()),
                'std_tfidf_weight': float(attn_weights[:, 0].std()),
                'mean_codebert_weight': float(attn_weights[:, 1].mean()),
                'std_codebert_weight': float(attn_weights[:, 1].std())
            }
            all_results['attention_analysis'] = attn_analysis
            
        except Exception as e:
            logger.error(f"Proposed method failed: {e}")
            proposed_results = None
            proposed_preds = None
            attn_weights = None
        
        # Comparison
        if baseline_a_results and proposed_results:
            logger.info("\n" + "=" * 70)
            logger.info("COMPARISON SUMMARY")
            logger.info("=" * 70)
            
            baseline_f1 = baseline_a_results['val_metrics']['macro_f1']
            proposed_f1 = proposed_results['val_metrics']['macro_f1']
            improvement = ((proposed_f1 - baseline_f1) / baseline_f1) * 100
            
            logger.info(f"Baseline A F1: {baseline_f1:.4f}")
            logger.info(f"Proposed F1: {proposed_f1:.4f}")
            logger.info(f"Improvement: {improvement:+.2f}%")
            
            all_results['comparison'] = {
                'baseline_f1': baseline_f1,
                'proposed_f1': proposed_f1,
                'improvement_percent': improvement
            }
        
        # Save results
        results_file = self.output_dir / 'experiment_results.json'
        with open(results_file, 'w') as f:
            json.dump(all_results, f, indent=2)
        
        logger.info(f"\nResults saved to {results_file}")
        
        # Save predictions for further analysis
        if proposed_preds is not None:
            pred_df = val_df.copy()
            pred_df['baseline_A_pred'] = baseline_a_preds if baseline_a_preds is not None else -1
            pred_df['proposed_pred'] = proposed_preds
            if attn_weights is not None:
                pred_df['tfidf_weight'] = attn_weights[:, 0]
                pred_df['codebert_weight'] = attn_weights[:, 1]
            
            pred_file = self.output_dir / 'predictions.csv'
            pred_df.to_csv(pred_file, index=False)
            logger.info(f"Predictions saved to {pred_file}")
        
        return all_results


def main():
    parser = argparse.ArgumentParser(description='Run comprehensive experiments')
    parser.add_argument('--task', type=str, required=True, choices=['A', 'B', 'C'],
                       help='Task to run experiments on')
    parser.add_argument('--data_dir', type=str, default='.',
                       help='Root directory containing task data')
    parser.add_argument('--output_dir', type=str, default='./experiments',
                       help='Output directory for results')
    parser.add_argument('--gpu', action='store_true',
                       help='Use GPU if available')
    
    args = parser.parse_args()
    
    # Create runner
    runner = ExperimentRunner( 
        task=args.task,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        use_gpu=args.gpu
    )
    
    # Run experiments
    results = runner.run_all_experiments()
    
    logger.info("\n" + "=" * 70)
    logger.info("EXPERIMENTS COMPLETED!")
    logger.info("=" * 70)
    logger.info(f"\nResults saved in: {args.output_dir}")
    logger.info("Next: Run evaluate_results.py to generate plots and analysis")


if __name__ == "__main__":
    main()