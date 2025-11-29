# SemEval-2026 Task 13: Machine-Generated Code Detection - Baseline Implementation

This repository contains baseline implementations for detecting machine-generated code across multiple programming languages, generators, and application scenarios.

## 📁 Project Structure

```
.
├── data_loader.py          # Data loading and management
├── preprocess.py           # Code preprocessing utilities
├── model_baseline_A.py     # Baseline A: TF-IDF + Logistic Regression
├── model_baseline_B.py     # Baseline B: CodeBERT Fine-tuning
├── train.py                # Training script
├── evaluate.py             # Evaluation script
├── requirements.txt        # Python dependencies
├── README.md               # This file
├── models/                 # Saved models (created after training)
│   ├── baseline_A/
│   └── baseline_B/
├── results/                # Evaluation results (created after evaluation)
└── plots/                  # Visualization plots (created after evaluation)
```

## 🚀 Quick Start

### 1. Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Data Preparation

Ensure your data is organized in the following structure:

```
task_A/
├── task_a_trial.parquet    # Main trial data file
├── id_to_label.json
└── label_to_id.json

task_B/
├── task_b_trial.parquet    # Main trial data file
├── id_to_label.json
└── label_to_id.json

task_C/
├── task_c_trial.parquet    # Main trial data file
├── id_to_label.json
└── label_to_id.json
```

**Note:** The trial parquet files contain all data. The data_loader will automatically split into train/validation sets.

**Verify your data structure:**
```bash
python verify_data_structure.py --task all
```

This will check if all required files exist and are properly formatted.

### 3. Training Models

#### Train Baseline A (TF-IDF + Logistic Regression)

```bash
python train.py --task A --baseline A --data_dir . --output_dir ./models
```

#### Train Baseline B (CodeBERT Fine-tuning)

```bash
python train.py --task A --baseline B --data_dir . --output_dir ./models --epochs 3 --batch_size 16
```

#### Train Both Baselines

```bash
python train.py --task A --baseline both --data_dir . --output_dir ./models --epochs 3
```

### 4. Evaluation

```bash
# Evaluate Baseline A
python evaluate.py --task A --baseline A --model_dir ./models --data_dir .

# Evaluate Baseline B
python evaluate.py --task A --baseline B --model_dir ./models --data_dir .

# Evaluate and compare both
python evaluate.py --task A --baseline both --model_dir ./models --data_dir . --save_predictions
```

## 📊 Baselines

### Baseline A: TF-IDF + Logistic Regression

**Approach**: Traditional machine learning approach using TF-IDF vectorization followed by Logistic Regression classification.

**Key Features**:
- TF-IDF vectorization with n-grams (1-2)
- Max features: 10,000
- Balanced class weights
- SAGA solver for optimization

**Advantages**:
- Fast training and inference
- Interpretable feature importance
- Low computational requirements
- No GPU needed

**Hyperparameters**:
- `max_features`: 10000
- `ngram_range`: (1, 2)
- `C`: 1.0
- `max_iter`: 1000

### Baseline B: CodeBERT Fine-tuning

**Approach**: Deep learning approach using pre-trained CodeBERT model fine-tuned for classification.

**Key Features**:
- Pre-trained on code corpora
- Transformer-based architecture
- Context-aware representations
- Transfer learning from code understanding

**Advantages**:
- State-of-the-art performance
- Captures semantic code patterns
- Handles long-range dependencies
- Language-agnostic representations

**Hyperparameters**:
- `model`: microsoft/codebert-base
- `max_length`: 256
- `learning_rate`: 2e-5
- `batch_size`: 16
- `num_epochs`: 3

## 📈 Results

After training and evaluation, results are saved in:

- `models/baseline_A/metrics.json` - Training metrics for Baseline A
- `models/baseline_B/metrics.json` - Training metrics for Baseline B
- `models/baseline_A/evaluation_results.json` - Detailed evaluation for Baseline A
- `models/baseline_B/evaluation_results.json` - Detailed evaluation for Baseline B
- `plots/` - Visualization plots including:
  - Confusion matrices
  - Baseline comparison charts

## 🔧 Preprocessing

### For Baseline A (TF-IDF + LogReg)
- Whitespace normalization
- Minimal code cleaning
- Preserves code structure

### For Baseline B (CodeBERT)
- Minimal preprocessing
- Preserves raw code
- Tokenization handled by CodeBERT tokenizer

## 📝 Code Structure

### Data Loader (`data_loader.py`)
- Loads parquet files
- Manages train/validation/test splits
- Handles label mappings
- Saves predictions in required format

### Preprocessor (`preprocess.py`)
- `CodePreprocessor`: More aggressive cleaning (for traditional ML)
- `MinimalPreprocessor`: Minimal cleaning (for deep learning)
- Statistics computation

### Baseline A (`model_baseline_A.py`)
- TF-IDF vectorization
- Logistic Regression training
- Feature importance analysis
- Model persistence

### Baseline B (`model_baseline_B.py`)
- CodeBERT model initialization
- Dataset preparation
- Fine-tuning with HuggingFace Trainer
- Evaluation utilities

### Training Script (`train.py`)
- Unified training interface
- Supports both baselines
- Automatic metric logging
- Model checkpointing

### Evaluation Script (`evaluate.py`)
- Model evaluation on test set
- Prediction generation
- Confusion matrix visualization
- Baseline comparison

## 🎯 Tasks

### Task A: Binary Classification
- Classes: Human vs Machine-generated
- Metric: Macro F1-score

### Task B: Multi-class Authorship Detection
- Classes: Human + 10 LLM families
- Metric: Macro F1-score

### Task C: Hybrid Code Detection
- Classes: Human, Machine, Hybrid, Adversarial
- Metric: Macro F1-score

## 💡 Usage Tips

1. **For quick experiments**: Use Baseline A (much faster)
2. **For best performance**: Use Baseline B (CodeBERT)
3. **Limited GPU memory**: Reduce `batch_size` in Baseline B
4. **Limited data**: Use Baseline A (less prone to overfitting)
5. **Production deployment**: Consider Baseline A for speed, B for accuracy

## 🔍 Troubleshooting

### Out of Memory (OOM) errors
```bash
# Reduce batch size
python train.py --task A --baseline B --batch_size 8

# Or reduce max_length
# Edit model_baseline_B.py and set max_length=128
```

### Slow training
```bash
# Use fewer epochs
python train.py --task A --baseline B --epochs 1

# Or use Baseline A instead
python train.py --task A --baseline A
```

## 📊 Expected Performance

| Baseline | Task A (F1) | Task B (F1) | Task C (F1) | Training Time |
|----------|-------------|-------------|-------------|---------------|
| A        | ~0.75-0.85  | ~0.65-0.75  | ~0.70-0.80  | < 5 minutes   |
| B        | ~0.85-0.92  | ~0.75-0.85  | ~0.80-0.88  | 30-60 minutes |

*Note: Actual performance depends on dataset size and hardware*

## 🤝 Task Division

| Team Member | Baseline | Components |
|-------------|----------|------------|
| Student 1   | Baseline A | TF-IDF + LogReg implementation |
| Student 2   | Baseline B | CodeBERT fine-tuning |
| Both        | Shared | data_loader.py, preprocess.py, train.py, evaluate.py |

## 📖 References

1. CodeBERT: https://arxiv.org/abs/2002.08155
2. SemEval-2026 Task 13: https://github.com/mbzuai-nlp/SemEval-2026-Task13
3. Scikit-learn: https://scikit-learn.org/
4. HuggingFace Transformers: https://huggingface.co/transformers/

## 📄 License

Apache License 2.0 (as per the original SemEval task)