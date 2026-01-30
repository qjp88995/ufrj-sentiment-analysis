# AGENTS.md - Guide for AI Coding Agents

> **Project**: IMDB Sentiment Analysis for TCC (Final Thesis)  
> **Focus**: Interpretability Research > Model Performance Comparison > Comprehensive Evaluation > Computational Efficiency  
> **Environment**: Python 3.11 + PyTorch 2.2.0 + CUDA 13.1 + NVIDIA RTX 5070 Ti 16GB

---

## 📚 Project Overview

This is a Master's thesis project (TCC - Trabalho de Conclusão de Curso) following ABNT standards, focusing on **sentiment classification of IMDB movie reviews** with emphasis on **model interpretability and explainability**.

**Dataset**:
- 50,000 labeled IMDB movie reviews (binary classification)
- 25,000 training samples (labeledTrainData.tsv)
- 25,000 test samples (testData.tsv)
- 50,000 unlabeled samples (unlabeledTrainData.tsv) for semi-supervised learning
- Labels: 0 (negative), 1 (positive)
- Source: Kaggle IMDB Dataset (see `data/README.md`)

**Models to Compare**:
1. Traditional ML (SVM, Random Forest) - baseline
2. LSTM/BiLSTM - deep learning baseline
3. BERT - transformer baseline
4. RoBERTa - optimized transformer
5. DistilBERT - lightweight transformer
6. GPT-2/LLaMA - generative models for classification (exploratory)

**Research Priorities**:
1. 🔍 **Interpretability** (Primary) - Attention visualization, LIME, SHAP, adversarial analysis
2. 📊 **Performance Comparison** - Accuracy, F1, ROC-AUC metrics
3. 🎯 **Comprehensive Evaluation** - Error analysis, case studies
4. ⚡ **Computational Efficiency** (Secondary) - Training time, memory usage

---

## ⚙️ Environment Setup

### Create Conda Environment

```bash
# Create new environment with Python 3.11
conda create -n sentiment-analysis python=3.11 -y
conda activate sentiment-analysis

# Install PyTorch with CUDA 13.1 support
conda install pytorch torchvision torchaudio pytorch-cuda=13.1 -c pytorch -c nvidia -y

# Install all dependencies
conda env create -f environment.yml
# OR use pip
pip install -r requirements.txt

# Install package in editable mode
pip install -e .
```

### Verify GPU Setup

```bash
# Check CUDA availability
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "import torch; print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"
python -c "import torch; print(f'CUDA version: {torch.version.cuda}')"

# Check GPU memory
nvidia-smi

# Expected output:
# CUDA available: True
# GPU: NVIDIA GeForce RTX 5070 Ti
# CUDA version: 13.1
```

### Extract Dataset

```bash
# Extract all zip files to data/raw/
bash scripts/extract_data.sh
```

---

## 🛠️ Command Reference

### Jupyter Notebook Commands

```bash
# Start Jupyter Lab (recommended)
jupyter lab --port=8888 --no-browser --ip=0.0.0.0

# Start Jupyter Notebook
jupyter notebook --port=8889

# Convert notebook to Python script
jupyter nbconvert --to script notebooks/01_data_exploration.ipynb

# Clear all notebook outputs (before committing)
jupyter nbconvert --clear-output --inplace notebooks/*.ipynb
# OR use nbstripout
nbstripout notebooks/*.ipynb
```

### Testing Commands

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_data_loader.py -v

# Run specific test function
pytest tests/test_data_loader.py::test_load_imdb_data -v

# Run tests with coverage report
pytest tests/ --cov=src --cov-report=html --cov-report=term-missing

# Run fast tests only (skip slow tests)
pytest -m "not slow" -v

# Run GPU tests only
pytest -m "gpu" -v

# Run tests in parallel (4 workers)
pytest tests/ -n 4

# Run with verbose output and stop on first failure
pytest tests/ -v -x
```

### Code Quality Commands

```bash
# Format code with black (100 char line length)
black src/ tests/ scripts/*.py --line-length=100

# Format notebooks with black
nbqa black notebooks/*.ipynb

# Sort imports with isort
isort src/ tests/ scripts/*.py

# Lint with flake8
flake8 src/ tests/ --max-line-length=100 --extend-ignore=E203,W503

# Analyze code with pylint
pylint src/ --max-line-length=100 --disable=C0103,C0114,R0913,R0914

# Type check with mypy
mypy src/ --ignore-missing-imports --allow-untyped-defs

# Run all code quality checks at once
bash scripts/lint_all.sh
```

### Model Training Commands

```bash
# Train traditional ML model (SVM)
python -m src.training.trainer --model svm --data data/processed/train.csv

# Train LSTM model
python -m src.training.trainer --model lstm --epochs 10 --batch-size 32 --lr 0.001

# Train BERT model
python -m src.training.trainer --model bert --epochs 3 --batch-size 16 --lr 2e-5 --max-length 512

# Train RoBERTa model
python -m src.training.trainer --model roberta --epochs 3 --batch-size 16 --lr 2e-5

# Train with mixed precision (faster, less memory)
python -m src.training.trainer --model bert --epochs 3 --fp16

# Resume training from checkpoint
python -m src.training.trainer --model bert --resume models/checkpoints/bert_epoch_2.pt

# Train all models sequentially
bash scripts/train_all.sh
```

### Model Evaluation Commands

```bash
# Evaluate single model
python -m src.evaluation.metrics --model models/final/bert.pt --test-data data/processed/test.csv

# Evaluate all models and generate comparison table
bash scripts/evaluate_all.sh

# Generate interpretability analysis
python -m src.interpretability.attention --model models/final/bert.pt --sample "This movie is excellent!"
python -m src.interpretability.lime_explainer --model models/final/bert.pt --num-samples 100
python -m src.interpretability.shap_explainer --model models/final/bert.pt --num-samples 100
```

---

## 📝 Code Style Guidelines

### 4.1 Import Organization

**Always organize imports in this order:**

```python
# 1. Standard library imports
import os
import sys
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any

# 2. Third-party library imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    AdamW,
    get_linear_schedule_with_warmup
)
from sklearn.metrics import accuracy_score, f1_score, classification_report

# 3. Local module imports
from src.data.loader import load_imdb_data
from src.data.preprocessing import clean_text, tokenize_text
from src.models.bert import BertClassifier
from src.training.trainer import train_model
from src.evaluation.metrics import calculate_metrics
from src.interpretability.attention import visualize_attention
from src.utils.config import Config
from src.utils.logger import get_logger
from src.utils.seed import set_seed
```

**Use isort to automatically organize:**
```bash
isort src/ tests/ --profile black --line-length 100
```

### 4.2 Type Annotations (Comprehensive)

**All functions must have complete type hints:**

```python
from typing import Dict, List, Tuple, Optional, Union, Any
import torch
from torch.utils.data import Dataset
import pandas as pd

def preprocess_text(
    text: str,
    max_length: int = 512,
    remove_html: bool = True,
    lowercase: bool = True
) -> Dict[str, Union[str, List[str]]]:
    """
    Preprocess review text for sentiment analysis.
    
    Args:
        text: Raw review text
        max_length: Maximum sequence length
        remove_html: Whether to remove HTML tags
        lowercase: Whether to convert to lowercase
        
    Returns:
        Dictionary containing:
            - 'clean_text': Cleaned text string
            - 'tokens': List of tokens
            
    Raises:
        ValueError: If text is empty or None
    """
    if not text:
        raise ValueError("Text cannot be empty")
    
    # Implementation
    clean_text = text.lower() if lowercase else text
    tokens = clean_text.split()
    
    return {
        'clean_text': clean_text,
        'tokens': tokens
    }


class ImdbDataset(Dataset):
    """PyTorch Dataset for IMDB reviews."""
    
    def __init__(
        self,
        data: pd.DataFrame,
        tokenizer: Any,
        max_length: int = 512
    ) -> None:
        """
        Initialize IMDB dataset.
        
        Args:
            data: DataFrame with 'review' and 'sentiment' columns
            tokenizer: Hugging Face tokenizer
            max_length: Maximum sequence length
        """
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self) -> int:
        """Return dataset size."""
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get single item from dataset.
        
        Args:
            idx: Index of item
            
        Returns:
            Dictionary with input_ids, attention_mask, and labels
        """
        review = self.data.iloc[idx]['review']
        label = self.data.iloc[idx]['sentiment']
        
        encoding = self.tokenizer(
            review,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': torch.tensor(label, dtype=torch.long)
        }
```

### 4.3 Naming Conventions

**Follow Python PEP 8 naming standards:**

- **Variables and functions**: `snake_case`
  ```python
  train_data = load_imdb_data('data/raw/labeledTrainData.tsv')
  accuracy_score = calculate_accuracy(predictions, labels)
  max_sequence_length = 512
  ```

- **Classes**: `PascalCase`
  ```python
  class ImdbDataset(Dataset):
      pass
  
  class BertClassifier(nn.Module):
      pass
  
  class AttentionVisualizer:
      pass
  ```

- **Constants**: `UPPER_SNAKE_CASE`
  ```python
  MAX_SEQ_LENGTH = 512
  BATCH_SIZE = 16
  LEARNING_RATE = 2e-5
  RANDOM_SEED = 42
  NUM_LABELS = 2
  ```

- **Private attributes/methods**: `_leading_underscore`
  ```python
  class Trainer:
      def __init__(self):
          self._internal_state = {}
          
      def _compute_loss(self, outputs, labels):
          return F.cross_entropy(outputs, labels)
  ```

- **Avoid keyword conflicts**: `trailing_underscore_`
  ```python
  class_ = 'positive'  # Avoid 'class' keyword
  type_ = 'classification'  # Avoid 'type' keyword
  ```

### 4.4 Error Handling

**Use custom exceptions and proper error handling:**

```python
# Define custom exceptions
class DataLoadError(Exception):
    """Raised when data loading fails."""
    pass


class ModelNotFoundError(Exception):
    """Raised when model checkpoint is not found."""
    pass


class GPUOutOfMemoryError(Exception):
    """Raised when GPU runs out of memory."""
    pass


# Proper error handling pattern
def load_model(model_path: Path, device: str = 'cuda') -> nn.Module:
    """
    Load trained model from checkpoint.
    
    Args:
        model_path: Path to model checkpoint
        device: Device to load model on
        
    Returns:
        Loaded PyTorch model
        
    Raises:
        ModelNotFoundError: If checkpoint file doesn't exist
        RuntimeError: If model loading fails
    """
    logger = get_logger(__name__)
    
    try:
        if not model_path.exists():
            raise ModelNotFoundError(f"Model checkpoint not found: {model_path}")
        
        logger.info(f"Loading model from {model_path}")
        checkpoint = torch.load(model_path, map_location=device)
        
        # Create model from config
        model = create_model(checkpoint['config'])
        model.load_state_dict(checkpoint['state_dict'])
        model.to(device)
        model.eval()
        
        logger.info(f"Model loaded successfully on {device}")
        return model
        
    except FileNotFoundError as e:
        logger.error(f"Checkpoint file not found: {e}")
        raise ModelNotFoundError(f"Failed to load model: {e}") from e
    
    except torch.cuda.OutOfMemoryError as e:
        logger.error("GPU out of memory while loading model")
        raise GPUOutOfMemoryError("Try loading on CPU with device='cpu'") from e
    
    except Exception as e:
        logger.error(f"Unexpected error loading model: {e}")
        raise RuntimeError(f"Model loading failed: {e}") from e
```

### 4.5 Documentation Strings (Google Style)

**All functions, classes, and modules must have comprehensive docstrings:**

```python
def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    epochs: int,
    device: torch.device,
    early_stopping_patience: int = 3,
    save_dir: Path = Path('models/checkpoints')
) -> Dict[str, List[float]]:
    """
    Train a PyTorch model for sentiment classification.
    
    This function implements a complete training loop with:
    - Gradient accumulation support
    - Mixed precision training (AMP)
    - Early stopping based on validation loss
    - Model checkpointing
    - Training history tracking
    
    Args:
        model: PyTorch model to train (e.g., BERT, LSTM)
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
        optimizer: Optimizer instance (e.g., AdamW)
        epochs: Number of training epochs
        device: Device to train on ('cuda' or 'cpu')
        early_stopping_patience: Number of epochs to wait before early stopping
        save_dir: Directory to save model checkpoints
    
    Returns:
        Dictionary containing training history:
            - 'train_loss': List of training loss per epoch
            - 'train_accuracy': List of training accuracy per epoch
            - 'val_loss': List of validation loss per epoch
            - 'val_accuracy': List of validation accuracy per epoch
    
    Raises:
        ValueError: If epochs < 1 or device is invalid
        RuntimeError: If CUDA out of memory
        
    Example:
        >>> model = BertForSequenceClassification.from_pretrained('bert-base-uncased')
        >>> optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
        >>> device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        >>> history = train_model(
        ...     model=model,
        ...     train_loader=train_loader,
        ...     val_loader=val_loader,
        ...     optimizer=optimizer,
        ...     epochs=3,
        ...     device=device
        ... )
        >>> print(f"Final validation accuracy: {history['val_accuracy'][-1]:.4f}")
        
    Note:
        - Model checkpoints are saved to save_dir after each epoch
        - Best model (based on validation loss) is saved separately
        - For interpretability analysis, use the saved model with
          src.interpretability modules
        - Set RANDOM_SEED before calling for reproducibility
    """
    # Implementation here
    pass
```

---

## 📓 Jupyter Notebook Conventions

### 5.1 Cell Organization Structure

**Every notebook should follow this structure:**

```
Cell 1:  [Markdown] Title and Overview
Cell 2:  [Markdown] Objectives and Research Questions
Cell 3:  [Code] Imports and Path Setup
Cell 4:  [Code] Configuration and Hyperparameters
Cell 5:  [Code] Random Seed Setup
Cell 6:  [Code] Device Setup (GPU/CPU)
Cell 7+: [Alternating Code/Markdown] Main Analysis
Last-2:  [Markdown] Key Findings
Last-1:  [Markdown] Conclusions and Next Steps
Last:    [Code] Save Results and Clean Up
```

### 5.2 Notebook Template

```python
# ============================================================================
# Cell 1: Title (Markdown)
# ============================================================================
"""
# 05 - BERT Fine-tuning for IMDB Sentiment Classification

**Author**: Your Name  
**Date**: 2026-01-31  
**Objective**: Fine-tune BERT-base-uncased for binary sentiment classification

**Research Questions**:
1. How does BERT compare to LSTM baseline?
2. What is the optimal learning rate for BERT on IMDB?
3. What attention patterns emerge for sentiment words?

**Expected Results**:
- Accuracy > 90%
- F1-Score > 0.90
- Clear attention on sentiment-bearing words
"""

# ============================================================================
# Cell 2: Imports (Code)
# ============================================================================
# Add project root to path
import os
import sys
from pathlib import Path

project_root = Path.cwd().parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# Standard library
import json
from typing import Dict, List

# Third-party
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    AdamW,
    get_linear_schedule_with_warmup
)
from tqdm.auto import tqdm

# Local modules
from src.data.loader import load_imdb_data
from src.data.dataset import ImdbDataset
from src.training.trainer import train_model
from src.evaluation.metrics import calculate_metrics, plot_confusion_matrix
from src.interpretability.attention import visualize_attention
from src.utils.seed import set_seed
from src.utils.gpu import get_device
from src.utils.logger import get_logger

# Setup logger
logger = get_logger(__name__)

# ============================================================================
# Cell 3: Configuration (Code)
# ============================================================================
# Reproducibility
RANDOM_SEED = 42
set_seed(RANDOM_SEED)

# Model configuration
MODEL_NAME = 'bert-base-uncased'
MAX_LENGTH = 512
NUM_LABELS = 2

# Training configuration
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
NUM_EPOCHS = 3
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01

# Paths
DATA_DIR = Path('../data/processed')
MODEL_DIR = Path('../models/checkpoints')
RESULTS_DIR = Path('../results')

# Device setup
device = get_device()
print(f"Using device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

# ============================================================================
# Cell 4: Data Loading (Code)
# ============================================================================
print("Loading IMDB dataset...")
train_df = pd.read_csv(DATA_DIR / 'train.csv')
val_df = pd.read_csv(DATA_DIR / 'val.csv')
test_df = pd.read_csv(DATA_DIR / 'test.csv')

print(f"Train samples: {len(train_df)}")
print(f"Val samples: {len(val_df)}")
print(f"Test samples: {len(test_df)}")

# Check class distribution
print("\nClass distribution:")
print(train_df['sentiment'].value_counts())

# ============================================================================
# Cell 5+: Continue with analysis...
# ============================================================================
```

### 5.3 Reproducibility Requirements

**Every notebook must ensure reproducibility:**

```python
# Set all random seeds
from src.utils.seed import set_seed

RANDOM_SEED = 42
set_seed(RANDOM_SEED)  # Sets PyTorch, NumPy, and Python random seeds

# The set_seed function should do this:
# import random
# import numpy as np
# import torch
#
# random.seed(RANDOM_SEED)
# np.random.seed(RANDOM_SEED)
# torch.manual_seed(RANDOM_SEED)
# torch.cuda.manual_seed_all(RANDOM_SEED)
# torch.backends.cudnn.deterministic = True
# torch.backends.cudnn.benchmark = False
```

**Record environment information:**

```python
# At the end of each notebook
environment_info = {
    'random_seed': RANDOM_SEED,
    'pytorch_version': torch.__version__,
    'cuda_version': torch.version.cuda,
    'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU',
    'date': '2026-01-31',
    'notebook': '05_bert_finetuning.ipynb'
}

# Save to results
with open(RESULTS_DIR / 'environment_info.json', 'w') as f:
    json.dump(environment_info, f, indent=2)
```

### 5.4 Memory Management

```python
# Clear large objects when done
del large_tensor
del model_outputs
torch.cuda.empty_cache()

# Use context managers for inference
with torch.no_grad():
    predictions = model(inputs)

# Garbage collection for very large operations
import gc
gc.collect()
torch.cuda.empty_cache()
```

### 5.5 Before Committing Notebooks

```bash
# Clear all outputs
jupyter nbconvert --clear-output --inplace notebooks/*.ipynb

# OR use nbstripout (recommended)
nbstripout notebooks/*.ipynb

# Check notebook quality
nbqa black notebooks/05_bert_finetuning.ipynb
nbqa isort notebooks/05_bert_finetuning.ipynb
nbqa flake8 notebooks/05_bert_finetuning.ipynb
```

---

## 🎓 Machine Learning Best Practices

### 6.1 Data Processing

**Train/Val/Test Split (80/10/10):**

```python
from sklearn.model_selection import train_test_split

# First split: 90% train+val, 10% test
train_val_data, test_data = train_test_split(
    full_data,
    test_size=0.1,
    random_state=42,
    stratify=full_data['sentiment']  # Maintain class balance
)

# Second split: ~80% train, ~10% val from original
train_data, val_data = train_test_split(
    train_val_data,
    test_size=0.111,  # 0.111 * 0.9 ≈ 0.1 of original
    random_state=42,
    stratify=train_val_data['sentiment']
)

print(f"Train: {len(train_data)} ({len(train_data)/len(full_data)*100:.1f}%)")
print(f"Val: {len(val_data)} ({len(val_data)/len(full_data)*100:.1f}%)")
print(f"Test: {len(test_data)} ({len(test_data)/len(full_data)*100:.1f}%)")
```

**Data Augmentation (for imbalanced classes):**

```python
from src.data.augmentation import (
    back_translation,
    synonym_replacement,
    random_insertion,
    random_deletion
)

# Augment minority class
minority_reviews = train_data[train_data['sentiment'] == 0]['review'].tolist()

augmented_reviews = []
for review in minority_reviews[:1000]:  # Augment 1000 samples
    # Random augmentation technique
    aug_review = synonym_replacement(review, n=3)
    augmented_reviews.append(aug_review)

# Add augmented data to training set
augmented_df = pd.DataFrame({
    'review': augmented_reviews,
    'sentiment': [0] * len(augmented_reviews)
})
train_data = pd.concat([train_data, augmented_df], ignore_index=True)
```

### 6.2 Model Training

**Checkpoint Saving Strategy:**

```python
# Save checkpoint after each epoch
checkpoint = {
    'epoch': epoch,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'scheduler_state_dict': scheduler.state_dict(),
    'train_loss': train_loss,
    'val_loss': val_loss,
    'val_accuracy': val_accuracy,
    'config': {
        'model_name': MODEL_NAME,
        'max_length': MAX_LENGTH,
        'batch_size': BATCH_SIZE,
        'learning_rate': LEARNING_RATE
    },
    'random_state': torch.get_rng_state(),
    'cuda_random_state': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
}

checkpoint_path = MODEL_DIR / f'bert_epoch_{epoch}.pt'
torch.save(checkpoint, checkpoint_path)
logger.info(f"Checkpoint saved to {checkpoint_path}")

# Save best model separately
if val_loss < best_val_loss:
    best_val_loss = val_loss
    best_model_path = MODEL_DIR / 'bert_best.pt'
    torch.save(checkpoint, best_model_path)
    logger.info(f"Best model saved with val_loss={val_loss:.4f}")
```

**Early Stopping:**

```python
from src.training.early_stopping import EarlyStopping

early_stopping = EarlyStopping(
    patience=3,
    verbose=True,
    delta=0.001,
    path=MODEL_DIR / 'bert_early_stop.pt'
)

for epoch in range(NUM_EPOCHS):
    train_loss = train_epoch(model, train_loader, optimizer, device)
    val_loss = validate_epoch(model, val_loader, device)
    
    # Check early stopping
    early_stopping(val_loss, model)
    if early_stopping.early_stop:
        logger.info(f"Early stopping triggered at epoch {epoch}")
        break
    
    scheduler.step()
```

**Learning Rate Scheduling:**

```python
from transformers import get_linear_schedule_with_warmup

# Calculate total training steps
total_steps = len(train_loader) * NUM_EPOCHS
warmup_steps = int(total_steps * WARMUP_RATIO)

# Create scheduler
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=warmup_steps,
    num_training_steps=total_steps
)

# Use in training loop
for batch in train_loader:
    # ... forward pass, loss calculation, backward pass ...
    optimizer.step()
    scheduler.step()  # Update learning rate
    optimizer.zero_grad()
```

### 6.3 Evaluation Metrics

**Comprehensive Metrics Calculation:**

```python
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

def calculate_all_metrics(y_true, y_pred, y_proba):
    """Calculate all evaluation metrics."""
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='binary'),
        'recall': recall_score(y_true, y_pred, average='binary'),
        'f1': f1_score(y_true, y_pred, average='binary'),
        'roc_auc': roc_auc_score(y_true, y_proba[:, 1])
    }
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    metrics['confusion_matrix'] = cm.tolist()
    
    # Per-class metrics
    report = classification_report(y_true, y_pred, output_dict=True)
    metrics['per_class'] = report
    
    return metrics

# Usage
y_true = test_data['sentiment'].values
y_pred = model.predict(test_data['review'])
y_proba = model.predict_proba(test_data['review'])

metrics = calculate_all_metrics(y_true, y_pred, y_proba)

# Save metrics
with open(RESULTS_DIR / 'metrics' / 'bert_metrics.json', 'w') as f:
    json.dump(metrics, f, indent=2)
```

**Visualization:**

```python
from src.evaluation.visualization import (
    plot_confusion_matrix,
    plot_roc_curve,
    plot_training_history
)

# Confusion matrix
plot_confusion_matrix(
    y_true,
    y_pred,
    classes=['Negative', 'Positive'],
    save_path=RESULTS_DIR / 'plots' / 'bert_confusion_matrix.png'
)

# ROC curve
plot_roc_curve(
    y_true,
    y_proba[:, 1],
    save_path=RESULTS_DIR / 'plots' / 'bert_roc_curve.png'
)

# Training history
plot_training_history(
    history,
    save_path=RESULTS_DIR / 'plots' / 'bert_training_history.png'
)
```

### 6.4 Interpretability Analysis (PRIMARY FOCUS)

**Attention Visualization:**

```python
from src.interpretability.attention import (
    extract_attention_weights,
    visualize_attention_heatmap,
    analyze_attention_heads
)

# Extract attention for a sample
sample_text = "This movie is absolutely excellent! I loved every minute of it."
inputs = tokenizer(sample_text, return_tensors='pt', return_attention_mask=True)
inputs = {k: v.to(device) for k, v in inputs.items()}

# Get attention weights
outputs = model(**inputs, output_attentions=True)
attentions = outputs.attentions  # Tuple of (batch_size, num_heads, seq_len, seq_len)

# Visualize last layer attention
tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
visualize_attention_heatmap(
    attention=attentions[-1][0],  # Last layer, first sample
    tokens=tokens,
    save_path=RESULTS_DIR / 'interpretability' / 'attention_maps' / 'example_positive.png'
)

# Analyze which heads focus on sentiment words
head_analysis = analyze_attention_heads(
    model=model,
    tokenizer=tokenizer,
    samples=test_data['review'].tolist()[:100],
    save_path=RESULTS_DIR / 'interpretability' / 'attention_head_analysis.json'
)
```

**LIME Explanations (Local Interpretability):**

```python
from lime.lime_text import LimeTextExplainer
from src.interpretability.lime_explainer import create_lime_explainer

# Create LIME explainer
explainer = LimeTextExplainer(class_names=['negative', 'positive'])

# Define prediction function
def predict_proba(texts):
    """Prediction function for LIME."""
    inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors='pt'
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)
    
    return probs.cpu().numpy()

# Explain a prediction
sample_review = test_data.iloc[0]['review']
explanation = explainer.explain_instance(
    text_instance=sample_review,
    classifier_fn=predict_proba,
    num_features=20,
    num_samples=5000
)

# Save HTML visualization
explanation.save_to_file(
    RESULTS_DIR / 'interpretability' / 'lime_explanations' / 'example_0.html'
)

# Get important features
important_features = explanation.as_list()
print("Most important features:")
for feature, weight in important_features[:10]:
    print(f"  {feature}: {weight:.4f}")
```

**SHAP Values (Global Interpretability):**

```python
import shap
from src.interpretability.shap_explainer import ShapBertExplainer

# Initialize SHAP explainer (this may take time)
shap_explainer = ShapBertExplainer(model, tokenizer, device=device)

# Calculate SHAP values for sample
test_samples = test_data['review'].tolist()[:100]
shap_values = shap_explainer.compute_shap_values(test_samples)

# Summary plot (global feature importance)
shap.summary_plot(
    shap_values,
    test_samples,
    show=False
)
plt.savefig(
    RESULTS_DIR / 'interpretability' / 'shap_values' / 'summary_plot.png',
    dpi=300,
    bbox_inches='tight'
)

# Force plot for individual sample
shap.force_plot(
    shap_explainer.expected_value,
    shap_values[0],
    test_samples[0],
    matplotlib=True,
    show=False
)
plt.savefig(
    RESULTS_DIR / 'interpretability' / 'shap_values' / 'force_plot_0.png',
    dpi=300,
    bbox_inches='tight'
)
```

**Adversarial Examples Analysis:**

```python
from src.interpretability.adversarial import (
    generate_adversarial_examples,
    analyze_model_robustness
)

# Generate adversarial examples
adversarial_results = generate_adversarial_examples(
    model=model,
    tokenizer=tokenizer,
    texts=test_data['review'].tolist()[:100],
    labels=test_data['sentiment'].tolist()[:100],
    method='textfooler',  # or 'hotflip', 'deepwordbug'
    max_perturbations=5,
    device=device
)

# Analyze results
robustness_metrics = analyze_model_robustness(adversarial_results)
print(f"Attack success rate: {robustness_metrics['success_rate']:.2%}")
print(f"Avg perturbations needed: {robustness_metrics['avg_perturbations']:.2f}")

# Save adversarial examples for analysis
adversarial_df = pd.DataFrame(adversarial_results)
adversarial_df.to_csv(
    RESULTS_DIR / 'interpretability' / 'adversarial_examples.csv',
    index=False
)
```

---

## 🔧 PyTorch & Transformers Specific Patterns

### 7.1 Device Management

```python
# Automatic device selection
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Check GPU details
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Total memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    print(f"CUDA version: {torch.version.cuda}")

# Move model to device
model = model.to(device)

# Move data to device
inputs = {k: v.to(device) for k, v in batch.items()}

# Multi-GPU support (if available)
if torch.cuda.device_count() > 1:
    print(f"Using {torch.cuda.device_count()} GPUs")
    model = nn.DataParallel(model)
```

### 7.2 DataLoader Configuration

```python
from torch.utils.data import DataLoader
from src.data.dataset import ImdbDataset

# Create dataset
train_dataset = ImdbDataset(train_df, tokenizer, max_length=512)

# Create DataLoader with optimal settings
train_loader = DataLoader(
    train_dataset,
    batch_size=16,
    shuffle=True,
    num_workers=4,  # Parallel data loading
    pin_memory=True,  # Faster CPU->GPU transfer
    drop_last=True,  # Drop incomplete batch
    persistent_workers=True  # Keep workers alive between epochs
)

# For validation/test (no shuffle, no drop_last)
val_loader = DataLoader(
    val_dataset,
    batch_size=32,  # Can use larger batch for inference
    shuffle=False,
    num_workers=4,
    pin_memory=True
)
```

### 7.3 Tokenizer Usage

```python
from transformers import AutoTokenizer

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')

# Single text encoding
encoded = tokenizer(
    "This is a sample review",
    padding='max_length',
    truncation=True,
    max_length=512,
    return_tensors='pt',
    return_attention_mask=True,
    return_token_type_ids=True
)

# Batch encoding (more efficient)
texts = ["Review 1", "Review 2", "Review 3"]
encoded = tokenizer(
    texts,
    padding=True,  # Pad to longest in batch
    truncation=True,
    max_length=512,
    return_tensors='pt'
)

# Access components
input_ids = encoded['input_ids']
attention_mask = encoded['attention_mask']

# Decode back to text
decoded = tokenizer.decode(input_ids[0], skip_special_tokens=True)
```

### 7.4 Model Save/Load

```python
from transformers import AutoModelForSequenceClassification

# Save Hugging Face model (recommended)
model.save_pretrained('models/final/bert')
tokenizer.save_pretrained('models/final/bert')

# Load Hugging Face model
model = AutoModelForSequenceClassification.from_pretrained('models/final/bert')
tokenizer = AutoTokenizer.from_pretrained('models/final/bert')

# Save custom PyTorch model (state dict only)
torch.save(model.state_dict(), 'models/final/lstm.pt')

# Load custom PyTorch model
model = LSTMClassifier(vocab_size=10000, embed_dim=300, hidden_dim=256)
model.load_state_dict(torch.load('models/final/lstm.pt', map_location=device))
model.eval()

# Save complete checkpoint
checkpoint = {
    'epoch': epoch,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'loss': loss,
    'config': config_dict
}
torch.save(checkpoint, 'models/checkpoints/checkpoint.pt')

# Load checkpoint
checkpoint = torch.load('models/checkpoints/checkpoint.pt', map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
start_epoch = checkpoint['epoch'] + 1
```

### 7.5 Mixed Precision Training (AMP)

```python
from torch.cuda.amp import autocast, GradScaler

# Initialize gradient scaler
scaler = GradScaler()

# Training loop with mixed precision
model.train()
for batch in train_loader:
    inputs = {k: v.to(device) for k, v in batch.items()}
    
    # Zero gradients
    optimizer.zero_grad()
    
    # Forward pass with autocast
    with autocast():
        outputs = model(**inputs)
        loss = outputs.loss
    
    # Backward pass with scaled gradients
    scaler.scale(loss).backward()
    
    # Gradient clipping (optional)
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    
    # Optimizer step with scaler
    scaler.step(optimizer)
    scaler.update()

print("Mixed precision training saves ~30-50% GPU memory")
```

---

## 🧪 Testing Guidelines

### 8.1 Test Structure

```python
# tests/test_data_loader.py
import pytest
from pathlib import Path
import pandas as pd
from src.data.loader import load_imdb_data, preprocess_review

@pytest.fixture
def sample_data_path():
    """Fixture providing sample data path."""
    return Path('data/raw/labeledTrainData.tsv')

@pytest.fixture
def sample_review():
    """Fixture providing a sample review."""
    return "This movie is <br />excellent! I loved it."

def test_load_imdb_data_shape(sample_data_path):
    """Test that loaded data has correct shape."""
    data = load_imdb_data(sample_data_path)
    
    assert isinstance(data, pd.DataFrame)
    assert len(data) == 25000
    assert list(data.columns) == ['id', 'sentiment', 'review']

def test_load_imdb_data_labels(sample_data_path):
    """Test that labels are binary."""
    data = load_imdb_data(sample_data_path)
    
    assert data['sentiment'].isin([0, 1]).all()
    assert data['sentiment'].nunique() == 2

def test_preprocess_review_html_removal(sample_review):
    """Test HTML tag removal."""
    cleaned = preprocess_review(sample_review, remove_html=True)
    
    assert '<br />' not in cleaned
    assert 'excellent' in cleaned

@pytest.mark.slow
def test_full_data_pipeline():
    """Integration test for full data pipeline."""
    # This is a slow test, marked to be skipped in quick runs
    pass

@pytest.mark.gpu
def test_model_on_gpu():
    """Test that requires GPU."""
    import torch
    if not torch.cuda.is_available():
        pytest.skip("GPU not available")
    
    # GPU-specific test
    pass
```

### 8.2 Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run quick tests only
pytest -m "not slow" -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html --cov-report=term-missing

# Run specific test file
pytest tests/test_data_loader.py -v

# Run specific test function
pytest tests/test_data_loader.py::test_load_imdb_data_shape -v

# Run in parallel
pytest tests/ -n 4
```

### 8.3 Coverage Goals

- **Data processing modules**: >80% coverage
- **Model definitions**: >60% coverage
- **Utility functions**: >90% coverage
- **Overall project**: >70% coverage

---

## ⚠️ Common Pitfalls and Solutions

### 10.1 CUDA Out of Memory

**Problem**: `RuntimeError: CUDA out of memory`

**Solutions**:

```python
# Solution 1: Reduce batch size
BATCH_SIZE = 8  # Instead of 16

# Solution 2: Gradient accumulation
ACCUMULATION_STEPS = 4
EFFECTIVE_BATCH_SIZE = BATCH_SIZE * ACCUMULATION_STEPS  # Still 32

for i, batch in enumerate(train_loader):
    outputs = model(**batch)
    loss = outputs.loss / ACCUMULATION_STEPS
    loss.backward()
    
    if (i + 1) % ACCUMULATION_STEPS == 0:
        optimizer.step()
        optimizer.zero_grad()

# Solution 3: Use gradient checkpointing
from transformers import BertForSequenceClassification

model = BertForSequenceClassification.from_pretrained(
    'bert-base-uncased',
    gradient_checkpointing=True  # Trade computation for memory
)

# Solution 4: Use DistilBERT instead
model = DistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased')

# Solution 5: Clear cache periodically
torch.cuda.empty_cache()
```

### 10.2 Tokenizer Maximum Length

**Problem**: Reviews longer than 512 tokens are truncated

**Solutions**:

```python
# Solution 1: Analyze length distribution
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')

lengths = [len(tokenizer.encode(text)) for text in train_data['review']]
print(f"Mean: {np.mean(lengths):.1f}")
print(f"Median: {np.median(lengths):.1f}")
print(f"95th percentile: {np.percentile(lengths, 95):.1f}")

# Solution 2: Use dynamic padding (saves memory)
from transformers import DataCollatorWithPadding
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# Solution 3: Truncate intelligently (keep important parts)
def smart_truncate(text, tokenizer, max_length=512):
    """Keep beginning and end, truncate middle."""
    tokens = tokenizer.tokenize(text)
    if len(tokens) <= max_length - 2:  # Account for [CLS] and [SEP]
        return text
    
    # Keep first 70% and last 30% of allowed tokens
    keep_start = int((max_length - 2) * 0.7)
    keep_end = (max_length - 2) - keep_start
    
    truncated_tokens = tokens[:keep_start] + tokens[-keep_end:]
    return tokenizer.convert_tokens_to_string(truncated_tokens)
```

### 10.3 Class Imbalance

**Problem**: Imbalanced dataset affects model performance

**Solutions**:

```python
# Check class distribution
class_counts = train_data['sentiment'].value_counts()
print(class_counts)

# Solution 1: Weighted loss
from torch.nn import CrossEntropyLoss

class_weights = 1.0 / torch.tensor([class_counts[0], class_counts[1]], dtype=torch.float)
class_weights = class_weights / class_weights.sum()  # Normalize
class_weights = class_weights.to(device)

criterion = CrossEntropyLoss(weight=class_weights)

# Solution 2: Focal loss (focuses on hard examples)
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()

criterion = FocalLoss(alpha=0.25, gamma=2.0)

# Solution 3: Oversample minority class
from imblearn.over_sampling import RandomOverSampler

ros = RandomOverSampler(random_state=42)
X_resampled, y_resampled = ros.fit_resample(
    train_data[['review']],
    train_data['sentiment']
)
```

### 10.4 Gradient Explosion/Vanishing

**Problem**: Gradients become too large or too small

**Solutions**:

```python
# Solution 1: Gradient clipping (always use for transformers)
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

# Solution 2: Use appropriate learning rate
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=2e-5,  # Small LR for pre-trained models
    weight_decay=0.01
)

# Solution 3: Monitor gradients
for name, param in model.named_parameters():
    if param.grad is not None:
        grad_norm = param.grad.norm().item()
        if grad_norm > 10:
            logger.warning(f"Large gradient in {name}: {grad_norm:.4f}")
        elif grad_norm < 1e-7:
            logger.warning(f"Small gradient in {name}: {grad_norm:.10f}")

# Solution 4: Use gradient accumulation
# (shown in CUDA OOM section above)
```

---

## 📄 TCC Thesis Integration

### 11.1 Export Results to LaTeX Format

```python
from src.evaluation.visualization import generate_latex_table

# Create comparison table
results_df = pd.DataFrame({
    'Model': ['SVM', 'Random Forest', 'LSTM', 'BiLSTM', 'BERT', 'RoBERTa', 'DistilBERT'],
    'Accuracy': [0.85, 0.84, 0.89, 0.90, 0.93, 0.94, 0.92],
    'Precision': [0.84, 0.83, 0.88, 0.89, 0.93, 0.94, 0.91],
    'Recall': [0.86, 0.85, 0.90, 0.91, 0.93, 0.94, 0.93],
    'F1-Score': [0.85, 0.84, 0.89, 0.90, 0.93, 0.94, 0.92],
    'Training Time (min)': [5, 8, 45, 50, 120, 130, 90]
})

# Generate LaTeX table
latex_code = results_df.to_latex(
    index=False,
    float_format="%.3f",
    caption="Comparison of model performance on IMDB dataset",
    label="tab:model_comparison",
    position="htbp"
)

# Save to file
with open('docs/tcc/tables/model_comparison.tex', 'w') as f:
    f.write(latex_code)
```

### 11.2 Export High-Resolution Figures

```python
import matplotlib.pyplot as plt

# Set publication-quality defaults
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 12
plt.rcParams['font.family'] = 'serif'

# Create figure
fig, ax = plt.subplots(figsize=(10, 6))
# ... plotting code ...

# Save as PDF (vector format, best for LaTeX)
plt.savefig(
    'docs/tcc/figures/attention_visualization.pdf',
    format='pdf',
    dpi=300,
    bbox_inches='tight',
    pad_inches=0.1
)

# Also save as PNG (for preview)
plt.savefig(
    'docs/tcc/figures/attention_visualization.png',
    format='png',
    dpi=300,
    bbox_inches='tight'
)
```

### 11.3 Reproducibility Statement

```python
# Include this in every notebook and script
REPRODUCIBILITY_INFO = """
Reproducibility Information:
- Random Seed: 42
- Python Version: 3.11
- PyTorch Version: 2.2.0
- Transformers Version: 4.36.0
- CUDA Version: 13.1
- GPU: NVIDIA GeForce RTX 5070 Ti (16GB)
- Operating System: Linux
- Date: 2026-01-31

All experiments can be reproduced by:
1. Setting up the environment: conda env create -f environment.yml
2. Extracting data: bash scripts/extract_data.sh
3. Running notebooks in order: 01_*.ipynb to 14_*.ipynb
"""

# Save to file
with open('docs/reproducibility.txt', 'w') as f:
    f.write(REPRODUCIBILITY_INFO)
```

---

## 🔄 Project Workflow

**Typical research workflow:**

1. **Data Exploration** (`notebooks/01_data_exploration.ipynb`)
   - Load and inspect dataset
   - Analyze class distribution
   - Visualize text length distribution
   - Identify data quality issues

2. **Data Preprocessing** (`notebooks/02_data_preprocessing.ipynb`)
   - Clean HTML tags, URLs, special characters
   - Create train/val/test splits
   - Save processed data

3. **Baseline Models** (`notebooks/03-04`)
   - Train traditional ML (SVM, Random Forest)
   - Train LSTM/BiLSTM
   - Establish baseline performance

4. **Transformer Models** (`notebooks/05-08`)
   - Fine-tune BERT, RoBERTa, DistilBERT
   - Experiment with GPT-2 for classification
   - Compare performance

5. **Model Comparison** (`notebooks/09`)
   - Evaluate all models on test set
   - Generate comparison tables and plots
   - Statistical significance testing

6. **Interpretability Analysis** (`notebooks/10-12`) - **PRIMARY FOCUS**
   - Attention visualization (all layers, all heads)
   - LIME explanations (local interpretability)
   - SHAP analysis (global interpretability)
   - Adversarial robustness testing

7. **Error Analysis** (`notebooks/13`)
   - Analyze misclassified examples
   - Identify patterns in errors
   - Case studies of interesting predictions

8. **Final Results** (`notebooks/14`)
   - Consolidate all findings
   - Generate publication-ready figures
   - Export tables for thesis

---

## 📚 Reference Resources

### Official Documentation
- **PyTorch**: https://pytorch.org/docs/stable/index.html
- **Transformers**: https://huggingface.co/docs/transformers/
- **Datasets**: https://huggingface.co/docs/datasets/
- **LIME**: https://github.com/marcotcr/lime
- **SHAP**: https://shap.readthedocs.io/
- **Captum**: https://captum.ai/
- **BertViz**: https://github.com/jessevig/bertviz

### Key Papers
- **BERT**: Devlin et al. (2019) - "BERT: Pre-training of Deep Bidirectional Transformers"
- **RoBERTa**: Liu et al. (2019) - "RoBERTa: A Robustly Optimized BERT Pretraining Approach"
- **DistilBERT**: Sanh et al. (2019) - "DistilBERT, a distilled version of BERT"
- **LIME**: Ribeiro et al. (2016) - "Why Should I Trust You?"
- **SHAP**: Lundberg & Lee (2017) - "A Unified Approach to Interpreting Model Predictions"
- **Attention Analysis**: Clark et al. (2019) - "What Does BERT Look At?"

### Useful Tutorials
- Hugging Face Course: https://huggingface.co/course
- PyTorch Tutorials: https://pytorch.org/tutorials/
- LIME Tutorial: https://marcotcr.github.io/lime/tutorials/
- SHAP Tutorial: https://shap-lrjball.readthedocs.io/en/latest/

---

## ✅ Quick Checklist for AI Agents

When working on this project, always:

- [ ] Set random seed (42) at the beginning of every notebook/script
- [ ] Use type hints for all function definitions
- [ ] Write comprehensive docstrings (Google style)
- [ ] Import modules in the correct order (stdlib → third-party → local)
- [ ] Use device management for all tensor operations
- [ ] Save checkpoints after each training epoch
- [ ] Clear notebook outputs before committing
- [ ] Run code formatters (black, isort) before committing
- [ ] Write tests for new utility functions
- [ ] Document all hyperparameters and configuration
- [ ] Save results to appropriate directories
- [ ] Focus on interpretability analysis (primary research goal)
- [ ] Generate high-quality figures for thesis (300 DPI, PDF format)
- [ ] Log all experiments and results systematically

---

**Last Updated**: 2026-01-31  
**Project Version**: 0.1.0  
**Maintained by**: TCC Research Team
