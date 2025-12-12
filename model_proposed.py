"""
Proposed Method: Hybrid Ensemble with Attention-Weighted Fusion
Combines TF-IDF features with CodeBERT embeddings using learnable attention weights
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report
from transformers import RobertaTokenizer, RobertaModel
from sklearn.feature_extraction.text import TfidfVectorizer
from pathlib import Path
import logging
import joblib

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AttentionFusion(nn.Module):
    """
    Attention-based fusion module to combine TF-IDF and CodeBERT features
    """
    def __init__(self, tfidf_dim, codebert_dim, hidden_dim, num_classes, dropout=0.3):
        super(AttentionFusion, self).__init__()
        
        # Feature projection layers
        self.tfidf_proj = nn.Linear(tfidf_dim, hidden_dim)
        self.codebert_proj = nn.Linear(codebert_dim, hidden_dim)
        
        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 2),
            nn.Softmax(dim=-1)
        )
        
        # Classification layers
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )
        
    def forward(self, tfidf_features, codebert_features):
        # Project features to same dimension
        tfidf_proj = self.tfidf_proj(tfidf_features)
        codebert_proj = self.codebert_proj(codebert_features)
        
        # Compute attention weights
        combined = torch.cat([tfidf_proj, codebert_proj], dim=-1)
        attention_weights = self.attention(combined)  # [batch_size, 2]
        
        # Weighted fusion
        fused = (attention_weights[:, 0:1] * tfidf_proj + 
                attention_weights[:, 1:2] * codebert_proj)
        
        # Classification
        logits = self.classifier(fused)
        
        return logits, attention_weights


class HybridEnsembleModel:
    """
    Proposed hybrid ensemble model combining TF-IDF and CodeBERT with attention fusion
    """
    
    def __init__(self, 
                 num_labels,
                 max_features=5000,
                 max_length=256,
                 hidden_dim=256,
                 learning_rate=1e-4,
                 batch_size=16,
                 num_epochs=10,
                 dropout=0.3,
                 device=None):
        """
        Initialize hybrid ensemble model
        
        Args:
            num_labels: Number of classification labels
            max_features: Maximum TF-IDF features
            max_length: Maximum sequence length for CodeBERT
            hidden_dim: Hidden dimension for fusion
            learning_rate: Learning rate
            batch_size: Batch size
            num_epochs: Number of training epochs
            dropout: Dropout rate
            device: Device (cuda/cpu)
        """
        self.num_labels = num_labels
        self.max_features = max_features
        self.max_length = max_length
        self.hidden_dim = hidden_dim
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.dropout = dropout
        
        # Device setup
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        # Initialize TF-IDF vectorizer
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 3),  # Extended to trigrams
            min_df=2,
            max_df=0.9,
            sublinear_tf=True
        )
        
        # Initialize CodeBERT
        self.tokenizer = RobertaTokenizer.from_pretrained('microsoft/codebert-base')
        self.codebert = RobertaModel.from_pretrained('microsoft/codebert-base')
        self.codebert.to(self.device)
        
        # Freeze CodeBERT initially (will fine-tune later)
        for param in self.codebert.parameters():
            param.requires_grad = False
        
        # Initialize fusion model
        self.fusion_model = None
        self.optimizer = None
        self.criterion = nn.CrossEntropyLoss()
        
        logger.info(f"Initialized Hybrid Ensemble Model")
        logger.info(f"  Device: {self.device}")
        logger.info(f"  Max TF-IDF features: {max_features}")
        logger.info(f"  Hidden dimension: {hidden_dim}")
        
    def extract_tfidf_features(self, texts, fit=False):
        """Extract TF-IDF features"""
        if fit:
            features = self.tfidf_vectorizer.fit_transform(texts)
        else:
            features = self.tfidf_vectorizer.transform(texts)
        return torch.FloatTensor(features.toarray()).to(self.device)
    
    def extract_codebert_features(self, texts):
        """Extract CodeBERT embeddings"""
        self.codebert.eval()
        
        embeddings_list = []
        
        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                batch_texts = texts[i:i + self.batch_size]
                
                # Tokenize
                inputs = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors='pt'
                )
                
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                # Get embeddings
                outputs = self.codebert(**inputs)
                embeddings = outputs.last_hidden_state[:, 0, :]  # CLS token
                embeddings_list.append(embeddings.cpu())
        
        return torch.cat(embeddings_list, dim=0).to(self.device)
    
    def fit(self, train_df, val_df):
        """
        Train the hybrid ensemble model
        
        Args:
            train_df: Training DataFrame with 'code' and 'label'
            val_df: Validation DataFrame
        """
        logger.info(f"Training Hybrid Ensemble on {len(train_df)} samples...")
        
        # Extract features
        logger.info("Extracting TF-IDF features...")
        train_tfidf = self.extract_tfidf_features(train_df['code'].tolist(), fit=True)
        val_tfidf = self.extract_tfidf_features(val_df['code'].tolist(), fit=False)
        
        logger.info("Extracting CodeBERT embeddings...")
        train_codebert = self.extract_codebert_features(train_df['code'].tolist())
        val_codebert = self.extract_codebert_features(val_df['code'].tolist())
        
        train_labels = torch.LongTensor(train_df['label'].values).to(self.device)
        val_labels = torch.LongTensor(val_df['label'].values).to(self.device)
        
        # Initialize fusion model
        tfidf_dim = train_tfidf.shape[1]
        codebert_dim = train_codebert.shape[1]
        
        self.fusion_model = AttentionFusion(
            tfidf_dim=tfidf_dim,
            codebert_dim=codebert_dim,
            hidden_dim=self.hidden_dim,
            num_classes=self.num_labels,
            dropout=self.dropout
        ).to(self.device)
        
        # Optimizer
        self.optimizer = torch.optim.AdamW(
            self.fusion_model.parameters(),
            lr=self.learning_rate,
            weight_decay=0.01
        )
        
        # Training loop
        self.train_losses = []
        self.val_losses = []
        self.train_accs = []
        self.val_accs = []
        
        best_val_f1 = 0
        patience = 5
        patience_counter = 0
        
        for epoch in range(self.num_epochs):
            # Training
            self.fusion_model.train()
            train_loss = 0
            train_correct = 0
            
            for i in range(0, len(train_tfidf), self.batch_size):
                batch_tfidf = train_tfidf[i:i + self.batch_size]
                batch_codebert = train_codebert[i:i + self.batch_size]
                batch_labels = train_labels[i:i + self.batch_size]
                
                self.optimizer.zero_grad()
                
                logits, _ = self.fusion_model(batch_tfidf, batch_codebert)
                loss = self.criterion(logits, batch_labels)
                
                loss.backward()
                self.optimizer.step()
                
                train_loss += loss.item()
                train_correct += (logits.argmax(1) == batch_labels).sum().item()
            
            train_loss /= (len(train_tfidf) // self.batch_size + 1)
            train_acc = train_correct / len(train_tfidf)
            
            # Validation
            self.fusion_model.eval()
            val_loss = 0
            val_preds = []
            
            with torch.no_grad():
                for i in range(0, len(val_tfidf), self.batch_size):
                    batch_tfidf = val_tfidf[i:i + self.batch_size]
                    batch_codebert = val_codebert[i:i + self.batch_size]
                    batch_labels = val_labels[i:i + self.batch_size]
                    
                    logits, _ = self.fusion_model(batch_tfidf, batch_codebert)
                    loss = self.criterion(logits, batch_labels)
                    
                    val_loss += loss.item()
                    val_preds.extend(logits.argmax(1).cpu().numpy())
            
            val_loss /= (len(val_tfidf) // self.batch_size + 1)
            val_acc = accuracy_score(val_labels.cpu().numpy(), val_preds)
            val_f1 = f1_score(val_labels.cpu().numpy(), val_preds, average='macro')
            
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accs.append(train_acc)
            self.val_accs.append(val_acc)
            
            logger.info(f"Epoch {epoch+1}/{self.num_epochs}")
            logger.info(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            logger.info(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}")
            
            # Early stopping
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                patience_counter = 0
                self.best_model_state = self.fusion_model.state_dict()
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    logger.info(f"Early stopping at epoch {epoch+1}")
                    break
        
        # Load best model
        self.fusion_model.load_state_dict(self.best_model_state)
        logger.info(f"Training complete! Best Val F1: {best_val_f1:.4f}")
    
    def predict(self, X):
        """Make predictions"""
        self.fusion_model.eval()
        
        # Extract features
        tfidf_features = self.extract_tfidf_features(X.tolist(), fit=False)
        codebert_features = self.extract_codebert_features(X.tolist())
        
        predictions = []
        attention_weights_list = []
        
        with torch.no_grad():
            for i in range(0, len(tfidf_features), self.batch_size):
                batch_tfidf = tfidf_features[i:i + self.batch_size]
                batch_codebert = codebert_features[i:i + self.batch_size]
                
                logits, attn_weights = self.fusion_model(batch_tfidf, batch_codebert)
                preds = logits.argmax(1).cpu().numpy()
                
                predictions.extend(preds)
                attention_weights_list.extend(attn_weights.cpu().numpy())
        
        return np.array(predictions), np.array(attention_weights_list)
    
    def evaluate(self, X_test, y_test):
        """Evaluate model"""
        logger.info(f"Evaluating on {len(X_test)} samples...")
        
        y_pred, attn_weights = self.predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(y_test, y_pred, average='macro')
        
        metrics = {
            'accuracy': accuracy,
            'macro_f1': macro_f1,
            'attention_weights': {
                'mean_tfidf_weight': float(attn_weights[:, 0].mean()),
                'mean_codebert_weight': float(attn_weights[:, 1].mean())
            }
        }
        
        logger.info(f"Accuracy: {accuracy:.4f}")
        logger.info(f"Macro F1: {macro_f1:.4f}")
        logger.info(f"Mean TF-IDF weight: {metrics['attention_weights']['mean_tfidf_weight']:.4f}")
        logger.info(f"Mean CodeBERT weight: {metrics['attention_weights']['mean_codebert_weight']:.4f}")
        
        logger.info("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        return metrics, y_pred, attn_weights
    
    def save(self, output_dir):
        """Save model"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save TF-IDF vectorizer
        joblib.dump(self.tfidf_vectorizer, output_path / 'tfidf_vectorizer.pkl')
        
        # Save fusion model
        torch.save({
            'model_state_dict': self.fusion_model.state_dict(),
            'num_labels': self.num_labels,
            'max_features': self.max_features,
            'hidden_dim': self.hidden_dim,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_accs': self.train_accs,
            'val_accs': self.val_accs
        }, output_path / 'fusion_model.pt')
        
        logger.info(f"Model saved to {output_dir}")
    
    @classmethod
    def load(cls, model_dir, device=None):
        """Load model"""
        model_path = Path(model_dir)
        
        # Load checkpoint
        checkpoint = torch.load(model_path / 'fusion_model.pt', 
                               map_location='cpu' if device == 'cpu' else None)
        
        # Create instance
        instance = cls(
            num_labels=checkpoint['num_labels'],
            max_features=checkpoint['max_features'],
            hidden_dim=checkpoint['hidden_dim'],
            device=device
        )
        
        # Load vectorizer
        instance.tfidf_vectorizer = joblib.load(model_path / 'tfidf_vectorizer.pkl')
        
        # Load fusion model
        tfidf_dim = instance.max_features
        codebert_dim = 768
        
        instance.fusion_model = AttentionFusion(
            tfidf_dim=tfidf_dim,
            codebert_dim=codebert_dim,
            hidden_dim=instance.hidden_dim,
            num_classes=instance.num_labels
        ).to(instance.device)
        
        instance.fusion_model.load_state_dict(checkpoint['model_state_dict'])
        instance.train_losses = checkpoint.get('train_losses', [])
        instance.val_losses = checkpoint.get('val_losses', [])
        instance.train_accs = checkpoint.get('train_accs', [])
        instance.val_accs = checkpoint.get('val_accs', [])
        
        logger.info(f"Model loaded from {model_dir}")
        
        return instance


if __name__ == "__main__":
    # Test the model
    logger.info("Testing Hybrid Ensemble Model...")
    
    # Mock data
    train_df = pd.DataFrame({
        'code': ["def hello(): return 'world'"] * 100,
        'label': [0, 1] * 50
    })
    
    val_df = pd.DataFrame({
        'code': ["def test(): return True"] * 20,
        'label': [0, 1] * 10
    })
    
    # Initialize and train
    model = HybridEnsembleModel(num_labels=2, num_epochs=2, batch_size=16)
    model.fit(train_df, val_df)
    
    # Evaluate
    metrics, _, _ = model.evaluate(val_df['code'], val_df['label'])
    print(f"\nTest metrics: {metrics}")