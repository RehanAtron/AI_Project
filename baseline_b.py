"""
Baseline B: CodeBERT Fine-tuning
Deep learning approach using pre-trained CodeBERT model
"""

import torch
import numpy as np
import pandas as pd
from transformers import (
    RobertaTokenizer,
    RobertaForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    DataCollatorWithPadding
)
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score, classification_report
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CodeBERTBaseline:
    """
    CodeBERT fine-tuning baseline model
    """
    
    def __init__(self,
                 num_labels: int,
                 model_name: str = "microsoft/codebert-base",
                 max_length: int = 256,
                 learning_rate: float = 2e-5,
                 batch_size: int = 16,
                 num_epochs: int = 3):
        """
        Initialize CodeBERT baseline
        
        Args:
            num_labels: Number of classification labels
            model_name: Pre-trained model name
            max_length: Maximum sequence length
            learning_rate: Learning rate for training
            batch_size: Batch size for training
            num_epochs: Number of training epochs
        """
        self.num_labels = num_labels
        self.model_name = model_name
        self.max_length = max_length
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        
        # Initialize tokenizer
        self.tokenizer = RobertaTokenizer.from_pretrained(model_name)
        
        # Initialize model
        self.model = RobertaForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
            problem_type="single_label_classification"
        )
        
        # Device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        
        logger.info(f"Initialized CodeBERT baseline")
        logger.info(f"  Model: {model_name}")
        logger.info(f"  Number of labels: {num_labels}")
        logger.info(f"  Max length: {max_length}")
        logger.info(f"  Device: {self.device}")
    
    def tokenize_function(self, examples):
        """Tokenize code samples"""
        return self.tokenizer(
            examples['code'],
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
    
    def prepare_dataset(self, df: pd.DataFrame) -> Dataset:
        """
        Prepare dataset for training/evaluation
        
        Args:
            df: DataFrame with 'code' and 'label' columns
            
        Returns:
            HuggingFace Dataset
        """
        # Create dataset
        dataset = Dataset.from_pandas(df[['code', 'label']])
        
        # Tokenize
        dataset = dataset.map(
            self.tokenize_function,
            batched=True,
            remove_columns=['code']
        )
        
        # Rename label column
        dataset = dataset.rename_column('label', 'labels')
        
        return dataset
    
    def compute_metrics(self, eval_pred):
        """Compute evaluation metrics"""
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)
        
        accuracy = accuracy_score(labels, predictions)
        macro_f1 = f1_score(labels, predictions, average='macro')
        
        return {
            'accuracy': accuracy,
            'macro_f1': macro_f1
        }
    
    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame, output_dir: str):
        """
        Train the model
        
        Args:
            train_df: Training DataFrame
            val_df: Validation DataFrame
            output_dir: Directory to save model
        """
        logger.info(f"Training CodeBERT on {len(train_df)} samples...")
        
        # Prepare datasets
        train_dataset = self.prepare_dataset(train_df)
        val_dataset = self.prepare_dataset(val_df)
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=self.num_epochs,
            per_device_train_batch_size=self.batch_size,
            per_device_eval_batch_size=self.batch_size,
            warmup_steps=500,
            weight_decay=0.01,
            logging_dir=f'{output_dir}/logs',
            logging_steps=100,
            eval_strategy="epoch",  # Changed from "steps" to "epoch"
            save_strategy="epoch",        # Changed from "steps" to "epoch"
            load_best_model_at_end=True,
            metric_for_best_model="macro_f1",
            greater_is_better=True,
            learning_rate=self.learning_rate,
            save_total_limit=2,
            report_to=[]
        )
        
        # Data collator
        data_collator = DataCollatorWithPadding(tokenizer=self.tokenizer)
        
        # Create callbacks list - only add EarlyStopping if we have evaluation
        callbacks = []
        if training_args.eval_strategy != "no":
            callbacks.append(EarlyStoppingCallback(early_stopping_patience=3))
        
        # Trainer
        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            tokenizer=self.tokenizer,
            data_collator=data_collator,
            compute_metrics=self.compute_metrics,
            callbacks=callbacks
        )
        
        # Train
        logger.info("Starting training...")
        self.trainer.train()
        
        # Save the final model
        self.save(output_dir)
        
        logger.info("Training complete!")
    
    def predict(self, X: pd.Series) -> np.ndarray:
        """
        Make predictions
        
        Args:
            X: Code samples
            
        Returns:
            Array of predicted labels
        """
        # Create temporary dataframe
        temp_df = pd.DataFrame({'code': X, 'label': [0] * len(X)})
        dataset = self.prepare_dataset(temp_df)
        
        # Predict
        predictions = self.trainer.predict(dataset)
        pred_labels = np.argmax(predictions.predictions, axis=1)
        
        return pred_labels
    
    def predict_proba(self, X: pd.Series) -> np.ndarray:
        """
        Get prediction probabilities
        
        Args:
            X: Code samples
            
        Returns:
            Array of class probabilities
        """
        temp_df = pd.DataFrame({'code': X, 'label': [0] * len(X)})
        dataset = self.prepare_dataset(temp_df)
        
        predictions = self.trainer.predict(dataset)
        probabilities = torch.softmax(torch.tensor(predictions.predictions), dim=-1).numpy()
        
        return probabilities
    
    def evaluate(self, X_test: pd.Series, y_test: pd.Series) -> dict:
        """
        Evaluate model performance
        
        Args:
            X_test: Test code samples
            y_test: True labels
            
        Returns:
            Dictionary with evaluation metrics
        """
        logger.info(f"Evaluating on {len(X_test)} samples...")
        
        # Create test dataset
        test_df = pd.DataFrame({'code': X_test, 'label': y_test})
        test_dataset = self.prepare_dataset(test_df)
        
        # Evaluate
        results = self.trainer.evaluate(test_dataset)
        
        # Make predictions for detailed report
        y_pred = self.predict(X_test)
        
        logger.info(f"Accuracy: {results['eval_accuracy']:.4f}")
        logger.info(f"Macro F1: {results['eval_macro_f1']:.4f}")
        
        # Classification report
        logger.info("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        return results
    
    def save(self, output_dir: str):
        """
        Save model to disk
        
        Args:
            output_dir: Directory to save model
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        
        logger.info(f"Saved model to {output_dir}")
    
    @classmethod
    def load(cls, model_dir: str, num_labels: int):
        """
        Load model from disk
        
        Args:
            model_dir: Directory containing saved model
            num_labels: Number of labels
            
        Returns:
            Loaded model instance
        """
        # Create instance
        instance = cls(num_labels=num_labels)
        
        # Load model with num_labels to ensure correct config
        instance.model = RobertaForSequenceClassification.from_pretrained(
            model_dir,
            num_labels=num_labels
        )
        instance.tokenizer = RobertaTokenizer.from_pretrained(model_dir)
        
        instance.model.to(instance.device)

        # Build a minimal Trainer so evaluate/predict work after loading
        try:
            eval_args = TrainingArguments(
                output_dir=str(Path(model_dir) / "eval"),
                per_device_eval_batch_size=instance.batch_size,
                report_to=[]
            )
        except Exception:
            # Fallback if TrainingArguments signature differs
            eval_args = TrainingArguments(output_dir=str(Path(model_dir) / "eval"), per_device_eval_batch_size=instance.batch_size)

        data_collator = DataCollatorWithPadding(tokenizer=instance.tokenizer)

        instance.trainer = Trainer(
            model=instance.model,
            args=eval_args,
            tokenizer=instance.tokenizer,
            data_collator=data_collator,
            compute_metrics=instance.compute_metrics
        )

        logger.info(f"Loaded model from {model_dir} and initialized Trainer for evaluation")

        return instance


if __name__ == "__main__":
    # Test the baseline
    logger.info("Testing CodeBERT baseline...")
    
    # Mock data
    train_df = pd.DataFrame({
        'code': [
            "def hello(): print('world')",
            "import numpy as np",
            "for i in range(10): print(i)",
            "class MyClass: pass"
        ] * 10,
        'label': [0, 1, 0, 1] * 10
    })
    
    val_df = pd.DataFrame({
        'code': [
            "def test(): return True",
            "import pandas as pd"
        ] * 5,
        'label': [0, 1] * 5
    })
    
    # Initialize model
    model = CodeBERTBaseline(num_labels=2, num_epochs=1)
    
    # Train (with small dataset, this is just for testing)
    # model.fit(train_df, val_df, output_dir="./test_output")
    
    logger.info("CodeBERT baseline test complete!")