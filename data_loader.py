"""
Data Loader Module
Handles loading parquet files and converting them to usable formats
"""

import pandas as pd
import json
from pathlib import Path
from typing import Tuple, Dict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataLoader:
    """
    Loads and manages dataset from parquet files for different tasks
    """
    
    def __init__(self, data_dir: str = ".", task: str = "A"):
        """
        Initialize DataLoader
        
        Args:
            data_dir: Root directory containing task folders
            task: Task identifier (A, B, or C)
        """
        self.data_dir = Path(data_dir)
        self.task = task
        self.task_dir = self.data_dir / f"task_{task}"
        
        # Load label mappings
        self.id_to_label = self._load_json(self.task_dir / "id_to_label.json")
        self.label_to_id = self._load_json(self.task_dir / "label_to_id.json")
        
        logger.info(f"Initialized DataLoader for Task {task}")
        logger.info(f"Number of classes: {len(self.id_to_label)}")
    
    def _load_json(self, filepath: Path) -> Dict:
        """Load JSON file"""
        with open(filepath, 'r') as f:
            return json.load(f)
    
    def load_train_data(self, filepath: str = None) -> pd.DataFrame:
        """
        Load training data from parquet file
        
        Args:
            filepath: Path to training parquet file. If None, uses default path
            
        Returns:
            DataFrame with columns: code, label, language, generator
        """
        if filepath is None:
            filepath = self.task_dir / f"task_{self.task.lower()}_trial.parquet"
        else:
            filepath = Path(filepath)
        
        logger.info(f"Loading training data from {filepath}")
        df = pd.read_parquet(filepath)
        
        logger.info(f"Loaded {len(df)} training samples")
        logger.info(f"Columns: {df.columns.tolist()}")
        logger.info(f"Label distribution:\n{df['label'].value_counts().sort_index()}")
        
        return df
    
    def get_train_val_split(self, train_df: pd.DataFrame, 
                           val_size: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split training data into train and validation sets
        
        Args:
            train_df: Training DataFrame
            val_size: Proportion of data to use for validation
            
        Returns:
            Tuple of (train_df, val_df)
        """
        from sklearn.model_selection import train_test_split
        
        train_split, val_split = train_test_split(
            train_df, 
            test_size=val_size, 
            random_state=42,
            stratify=train_df['label']
        )
        
        logger.info(f"Split: {len(train_split)} train, {len(val_split)} validation")
        
        return train_split, val_split
    
    def save_predictions(self, ids, predictions, output_path: str):
        """
        Save predictions in required CSV format
        
        Args:
            ids: List of sample IDs
            predictions: List of predicted label IDs
            output_path: Path to save CSV file
        """
        df = pd.DataFrame({
            'ID': ids,
            'prediction': predictions
        })
        
        df.to_csv(output_path, index=False)
        logger.info(f"Saved predictions to {output_path}")
    
    def get_num_classes(self) -> int:
        """Get number of classes for the task"""
        return len(self.id_to_label)


# if __name__ == "__main__":
#     # # Test the data loader
#     # loader = DataLoader(data_dir=".", task="A")
#     # train_df = loader.load_train_data()
#     # print(train_df.head())
#     # loader = DataLoader(data_dir=".", task="B")
#     # train_df = loader.load_train_data()
#     # print(train_df.head())
#     # loader = DataLoader(data_dir=".", task="C")
#     # train_df = loader.load_train_data()
#     # print(train_df.head())