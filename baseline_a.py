"""
Baseline A: TF-IDF + Logistic Regression
Traditional ML approach using TF-IDF vectorization and Logistic Regression classifier
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, accuracy_score
import joblib
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TFIDFLogisticRegressionBaseline:
    """
    TF-IDF + Logistic Regression baseline model
    """
    
    def __init__(self, 
                 max_features: int = 10000,
                 ngram_range: tuple = (1, 2),
                 max_iter: int = 1000,
                 C: float = 1.0,
                 class_weight: str = 'balanced'):
        """
        Initialize TF-IDF + LogReg baseline
        
        Args:
            max_features: Maximum number of TF-IDF features
            ngram_range: N-gram range for TF-IDF
            max_iter: Maximum iterations for Logistic Regression
            C: Regularization strength
            class_weight: Class weighting strategy
        """
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.max_iter = max_iter
        self.C = C
        self.class_weight = class_weight
        
        # Initialize vectorizer and classifier
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            strip_accents='unicode',
            lowercase=True,
            analyzer='word',
            token_pattern=r'\w+',
            min_df=2,
            max_df=0.95,
            sublinear_tf=True
        )
        
        self.classifier = LogisticRegression(
            max_iter=max_iter,
            C=C,
            class_weight=class_weight,
            random_state=42,
            n_jobs=-1,
            solver='saga'
        )
        
        logger.info(f"Initialized TF-IDF + LogReg baseline")
        logger.info(f"  Max features: {max_features}")
        logger.info(f"  N-gram range: {ngram_range}")
        logger.info(f"  C: {C}")
    
    def fit(self, X_train: pd.Series, y_train: pd.Series):
        """
        Train the model
        
        Args:
            X_train: Training code samples
            y_train: Training labels
        """
        logger.info(f"Training TF-IDF + LogReg on {len(X_train)} samples...")
        
        # Vectorize training data
        logger.info("Fitting TF-IDF vectorizer...")
        X_train_tfidf = self.vectorizer.fit_transform(X_train)
        logger.info(f"TF-IDF shape: {X_train_tfidf.shape}")
        
        # Train classifier
        logger.info("Training Logistic Regression classifier...")
        self.classifier.fit(X_train_tfidf, y_train)
        
        logger.info("Training complete!")
    
    def predict(self, X: pd.Series) -> np.ndarray:
        """
        Make predictions
        
        Args:
            X: Code samples to predict
            
        Returns:
            Array of predicted labels
        """
        X_tfidf = self.vectorizer.transform(X)
        predictions = self.classifier.predict(X_tfidf)
        return predictions
    
    def predict_proba(self, X: pd.Series) -> np.ndarray:
        """
        Get prediction probabilities
        
        Args:
            X: Code samples
            
        Returns:
            Array of class probabilities
        """
        X_tfidf = self.vectorizer.transform(X)
        probabilities = self.classifier.predict_proba(X_tfidf)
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
        
        # Make predictions
        y_pred = self.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(y_test, y_pred, average='macro')
        
        metrics = {
            'accuracy': accuracy,
            'macro_f1': macro_f1
        }
        
        logger.info(f"Accuracy: {accuracy:.4f}")
        logger.info(f"Macro F1: {macro_f1:.4f}")
        
        # Detailed classification report
        logger.info("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        return metrics
    
    def save(self, output_dir: str):
        """
        Save model to disk
        
        Args:
            output_dir: Directory to save model
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save vectorizer
        vectorizer_path = output_path / "vectorizer.pkl"
        joblib.dump(self.vectorizer, vectorizer_path)
        logger.info(f"Saved vectorizer to {vectorizer_path}")
        
        # Save classifier
        classifier_path = output_path / "classifier.pkl"
        joblib.dump(self.classifier, classifier_path)
        logger.info(f"Saved classifier to {classifier_path}")
    
    @classmethod
    def load(cls, model_dir: str):
        """
        Load model from disk
        
        Args:
            model_dir: Directory containing saved model
            
        Returns:
            Loaded model instance
        """
        model_path = Path(model_dir)
        
        # Load vectorizer
        vectorizer_path = model_path / "vectorizer.pkl"
        vectorizer = joblib.load(vectorizer_path)
        
        # Load classifier
        classifier_path = model_path / "classifier.pkl"
        classifier = joblib.load(classifier_path)
        
        # Create model instance
        model = cls()
        model.vectorizer = vectorizer
        model.classifier = classifier
        
        logger.info(f"Loaded model from {model_dir}")
        
        return model
    
    def get_feature_importance(self, top_n: int = 20) -> dict:
        """
        Get most important features for each class
        
        Args:
            top_n: Number of top features to return
            
        Returns:
            Dictionary mapping class to top features
        """
        feature_names = np.array(self.vectorizer.get_feature_names_out())
        
        importance_dict = {}
        
        for class_idx, coef in enumerate(self.classifier.coef_):
            top_indices = np.argsort(np.abs(coef))[-top_n:][::-1]
            top_features = feature_names[top_indices]
            top_weights = coef[top_indices]
            
            importance_dict[class_idx] = list(zip(top_features, top_weights))
        
        return importance_dict


if __name__ == "__main__":
    # Test the baseline
    from data_loader import DataLoader
    from preprocess import CodePreprocessor
    
    # Mock data for testing
    X_train = pd.Series([
        "def hello(): print('world')",
        "import numpy as np; x = np.array([1,2,3])",
        "for i in range(10): print(i)",
        "class MyClass: pass"
    ])
    y_train = pd.Series([0, 1, 0, 1])
    
    # Initialize and train
    model = TFIDFLogisticRegressionBaseline(max_features=1000)
    model.fit(X_train, y_train)
    
    # Predict
    predictions = model.predict(X_train)
    print(f"Predictions: {predictions}")
    
    # Evaluate
    metrics = model.evaluate(X_train, y_train)
    print(f"Metrics: {metrics}")
