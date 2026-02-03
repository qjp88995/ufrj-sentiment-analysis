# AGENTS.md - Guide for AI Coding Agents

> **Project**: IMDB Sentiment Analysis for TCC (Final Thesis)  
> **Status**: ✅ **COMPLETED** (Feb 2-3, 2026)  
> **Phase**: Maintenance and Extension  
> **Environment**: Python 3.14.2 + PyTorch 2.10.0+cu130 + CUDA 13.0 + RTX 5070 Ti 16GB  
> **Conda Env**: `sentiment-analysis` ⚠️ **ALWAYS activate this environment!**

---

## 🎉 PROJECT COMPLETION STATUS

**Completion Date**: February 2-3, 2026  
**Development Time**: 3 days (Jan 31 - Feb 2)

### Quick Facts
- ✅ **Thesis**: 42,100 words, 7 chapters, 39 figures, 47 references
- ✅ **Models**: SVM (87.64%), BiLSTM (85.48%), BERT (93.04%)
- ✅ **Notebooks**: 8 completed and executed
- ✅ **Interpretability**: 20 visualizations (7.0 MB)
- ✅ **Testing**: 47 tests, 77% coverage
- ✅ **Documentation**: Organized in `docs/tcc/` and `archive/`

### Key Documents
- 📄 **Most Comprehensive**: `docs/tcc/THESIS_100_PERCENT_COMPLETE.md` (19 KB)
- 📄 **Current Status**: `PROJECT_STATUS.md` (7.8 KB)
- 📄 **Quick Start**: `QUICKSTART.md` (5.0 KB)
- 📦 **Development History**: `archive/` (41 files, 476 KB)

---

## 📚 Project Overview

### Completed Research

Master's thesis successfully completed on Feb 2-3, 2026, focusing on **sentiment classification of IMDB movie reviews** with emphasis on **model interpretability**.

**Dataset**: 50,000 labeled IMDB movie reviews
- Binary classification: 0 (negative), 1 (positive)
- Original: 25K train, 25K test
- Processed: 20K train / 2.5K val / 2.5K test (80/10/10 stratified split)
- Source: Kaggle IMDB Dataset

**Models Implemented**:

| Model | Accuracy | F1 | ROC-AUC | Training Time | Size |
|-------|----------|----|---------|--------------:|------|
| **SVM** | 87.64% | 0.8761 | 0.9524 | 0.45s | 79 KB |
| **BiLSTM** | 85.48% | 0.8540 | 0.9301 | 45min | 57 MB |
| **BERT** | **93.04%** | **0.9308** | **0.9812** | 2h | 418 MB |

**Key Research Findings**:
1. 🔍 **Hierarchical Feature Extraction**: BERT layers show shallow→middle→deep = lexical→syntactic→semantic patterns
2. ⚠️ **BiLSTM Anomaly**: BiLSTM underperformed SVM (85.48% < 87.64%), 5 root causes identified
3. 🤝 **Multi-method Consistency**: Attention ↔ LIME ↔ SHAP correlation = 0.82 (p<0.001)
4. 📈 **Statistical Significance**: BERT vs SVM/BiLSTM (McNemar test, p<0.001)

**Research Priority**: Interpretability > Performance > Evaluation > Efficiency

---

## ⚙️ Environment Setup

### System Requirements

**Hardware** (Tested Configuration):
- **GPU**: NVIDIA GeForce RTX 5070 Ti (16 GB, sm_120 Blackwell architecture)
- **RAM**: 16 GB minimum (32 GB recommended)
- **Storage**: 10 GB for data + models
- **CPU**: Multi-core processor (8+ cores recommended)

**Software**:
- **OS**: Linux/Ubuntu (tested) or Windows WSL2
- **Conda**: Miniconda or Anaconda
- **NVIDIA Driver**: 591.86 or higher
- **CUDA**: 13.0 (installed via PyTorch)

### Conda Environment: `sentiment-analysis`

⚠️ **CRITICAL**: This project runs in a conda virtual environment. **Always activate before running any code**.

```bash
# Activate environment before ANY command
conda activate sentiment-analysis

# Verify activation
which python
# Expected output: /home/calf/miniconda3/envs/sentiment-analysis/bin/python
```

**Actual Environment Versions** (Verified):
```
Python:        3.14.2 (conda-forge)
PyTorch:       2.10.0+cu130
CUDA:          13.0
GPU:           NVIDIA GeForce RTX 5070 Ti (16 GB)
Driver:        591.86
Transformers:  4.57.6
scikit-learn:  1.8.0
pandas:        3.0.0
numpy:         2.3.5
LIME:          0.2.0.1
SHAP:          0.50.0
```

### Creating Environment from Scratch

If you need to recreate the environment:

```bash
# 1. Create conda environment with Python 3.14
conda create -n sentiment-analysis python=3.14 -y
conda activate sentiment-analysis

# 2. Install PyTorch with CUDA 13.0 support (REQUIRED for RTX 5070 Ti)
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130

# 3. Install all other dependencies
pip install -r requirements.txt

# 4. Verify GPU availability
python -c "import torch; print(f'CUDA Available: {torch.cuda.is_available()}')"
python -c "import torch; print(f'GPU: {torch.cuda.get_device_name(0)}')"

# Expected output:
# CUDA Available: True
# GPU: NVIDIA GeForce RTX 5070 Ti
```

### Verify GPU Setup

```bash
# Check CUDA and GPU
conda activate sentiment-analysis
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import torch; print(f'CUDA: {torch.version.cuda}')"
python -c "import torch; print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"

# Check GPU memory
nvidia-smi

# Expected output:
# PyTorch: 2.10.0+cu130
# CUDA: 13.0
# GPU: NVIDIA GeForce RTX 5070 Ti
```

### Known Issues (All Resolved)

#### Issue 1: GPU Compatibility (sm_120 Blackwell Architecture) ✅ SOLVED

**Problem**:
- RTX 5070 Ti uses sm_120 (Blackwell) architecture
- PyTorch versions < 2.10.0 don't support this architecture
- Error: `no kernel image is available for execution on the device`

**Solution**:
```bash
# Must use PyTorch 2.10.0+ with CUDA 13.0
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
```

**Reference**: `archive/01_setup/GPU_SUCCESS_REPORT.md`

---

#### Issue 2: LIME IPython Display Error ✅ SOLVED

**Problem**:
- `display.HTML.show_in_notebook()` not available in IPython 8.x
- Error when calling `explanation.show_in_notebook()`

**Solution**:
```python
# Comment out the show_in_notebook() call
# explanation.show_in_notebook()  # Not available in IPython 8.x

# Only save to HTML file
explanation.save_to_file('results/interpretability/lime/lime_explanation.html')
```

**Reference**: `archive/03_fixes/LIME_NOTEBOOK_FIX.md`

---

#### Issue 3: GPU Out of Memory (OOM) with LIME ✅ SOLVED

**Problem**:
- LIME generating 5,000 samples causes OOM on 16 GB GPU
- Error: `RuntimeError: CUDA out of memory`

**Solution**:
```python
# Reduce num_samples from 5000 to 1000
explanation = explainer.explain_instance(
    text_instance=text,
    classifier_fn=predict_proba,
    num_features=20,
    num_samples=1000  # Reduced from 5000
)

# Add cache clearing after each explanation
import torch
torch.cuda.empty_cache()
```

**Reference**: `archive/03_fixes/OOM_FIX_REPORT.md`

---

## 📁 Project Structure

```
sentiment-analysis2/
├── README.md                       # Project overview
├── AGENTS.md                       # This file - AI development guide
├── PROJECT_STATUS.md               # Current project status
├── requirements.txt                # Python dependencies (updated Feb 3)
│
├── archive/                        # Development history (NEW: Feb 3, 2026)
│   ├── README.md                  # Archive documentation
│   ├── CLEANUP_SUMMARY.md         # Detailed cleanup report
│   ├── 01_setup/                  # Environment setup logs (5 files, 64KB)
│   │   ├── GPU_SUCCESS_REPORT.md  # GPU compatibility solution
│   │   ├── SETUP_REPORT.md
│   │   └── ENVIRONMENT_INFO.txt
│   ├── 02_development/            # Development progress (11 files, 96KB)
│   ├── 03_fixes/                  # Issue resolutions (5 files, 44KB)
│   │   ├── OOM_FIX_REPORT.md
│   │   └── LIME_NOTEBOOK_FIX.md
│   ├── 04_chapter_reports/        # Chapter completion (11 files, 172KB)
│   ├── 05_daily_logs/             # Daily work logs (4 files, 52KB)
│   ├── 06_temp_files/             # Deprecated files (6 files, ~34KB)
│   │   └── QUICKSTART_DEPRECATED.md  # Old quick start guide
│   └── 07_reports/                # Temporary operation reports ⭐
│       ├── README.md              # Report management policy
│       ├── CLEANUP_COMPLETE.md    # Cleanup operation report
│       └── AGENTS_UPDATE_COMPLETE.md  # Documentation update report
│
├── data/
│   ├── raw/                       # Original IMDB data (not in git)
│   │   ├── labeledTrainData.tsv  # 25K labeled reviews
│   │   ├── testData.tsv          # 25K test reviews
│   │   └── unlabeledTrainData.tsv # 50K unlabeled reviews
│   └── processed/                 # Processed data
│       ├── train.csv             # 20K samples (80%)
│       ├── val.csv               # 2.5K samples (10%)
│       └── test.csv              # 2.5K samples (10%)
│
├── docs/
│   └── tcc/                       # Thesis chapters
│       ├── THESIS_100_PERCENT_COMPLETE.md  # Most comprehensive (19KB)
│       ├── PROGRESS_SUMMARY.md             # Progress summary (14KB)
│       ├── FIGURES_STRUCTURE.md            # Figure management (20KB)
│       ├── main.md                         # Thesis main file (7.4KB)
│       └── chapters/                       # Chapter markdown files
│           ├── chapter1_Introduction.md                (3,200 words)
│           ├── chapter2_Literature_Review.md           (6,500 words)
│           ├── chapter3_Dataset_and_Methodology.md     (6,800 words)
│           ├── chapter4_Model_Implementation.md        (5,800 words)
│           ├── chapter5_Experimental_Results.md        (5,500 words)
│           ├── chapter6_interpretability.md            (12,000 words)
│           └── chapter7_Conclusion_and_Future_Work.md  (2,300 words)
│
├── models/                        # Trained models (not in git, use Git LFS)
│   └── final/
│       ├── svm_model.pkl         # SVM (79 KB)
│       ├── lstm_best.pt          # BiLSTM (57 MB)
│       ├── bert_best.pt          # BERT checkpoint (418 MB)
│       └── bert_sentiment/       # BERT HuggingFace format
│
├── notebooks/                     # Jupyter notebooks (8 total)
│   ├── 01_data_exploration.ipynb          ✅ Completed (Jan 31)
│   ├── 02_data_preprocessing.ipynb        ✅ Completed (Jan 31)
│   ├── 03_svm_baseline.ipynb             ✅ Completed (Feb 2)
│   ├── 04_lstm_baseline.ipynb            ✅ Completed (Feb 2)
│   ├── 05_bert_finetuning.ipynb          ✅ Completed (Jan 31)
│   ├── 10_attention_visualization.ipynb   ✅ Completed (Feb 1)
│   ├── 11_lime_explanations.ipynb        ✅ Completed (Feb 1)
│   └── 12_shap_analysis.ipynb            ✅ Completed (Feb 1)
│
├── results/                       # Experimental results
│   ├── metrics/                  # JSON metrics files
│   │   ├── svm_test_metrics.json
│   │   ├── lstm_test_metrics.json
│   │   └── bert_test_metrics.json
│   ├── plots/                    # General figures
│   ├── tables/                   # CSV result tables
│   │   ├── model_comparison.csv
│   │   └── model_comparison_summary.csv
│   └── interpretability/         # Interpretability outputs (7.0 MB)
│       ├── attention/            # 8 figures (1.9 MB)
│       │   ├── attention_layer_*.{pdf,png}
│       │   └── attention_statistics.csv
│       ├── lime/                 # 6 files (5.0 MB)
│       │   ├── lime_explanation_*.html (3 interactive)
│       │   ├── lime_feature_importance.{pdf,png}
│       │   └── lime_feature_importance.csv
│       └── shap/                 # 2 figures (132 KB)
│           ├── shap_summary.{pdf,png}
│           └── shap_values_summary.csv
│
├── src/                          # Source code (~820 lines)
│   ├── __init__.py
│   ├── data/                     # Data processing modules
│   │   ├── loader.py
│   │   ├── preprocessor.py
│   │   └── dataset.py
│   ├── models/                   # Model definitions (placeholder)
│   ├── training/                 # Training utilities (placeholder)
│   ├── evaluation/               # Evaluation metrics
│   │   └── metrics.py
│   ├── interpretability/         # Interpretability tools (placeholder)
│   └── utils/                    # Utility functions
│       ├── config.py
│       ├── logger.py
│       └── seed.py
│
└── tests/                        # Test suite (47 tests, 77% coverage)
    ├── __init__.py
    ├── test_data_loader.py
    ├── test_preprocessor.py
    └── test_metrics.py
```

**Important Notes**:
1. **Conda Environment**: Always activate `sentiment-analysis` before running code
2. **Archive Directory**: Contains complete development history (Feb 3, 2026 cleanup)
3. **Model Files**: Not in git repository (too large), use Git LFS or download separately
4. **All Notebooks**: Executed and produce the reported results
5. **Interpretability Outputs**: 20 high-quality figures (300 DPI, PDF+PNG formats)

---

## 📋 Temporary Report File Management Policy

### Overview

Temporary reports are documentation files created after completing significant operations (e.g., cleanup, refactoring, updates). These reports provide valuable historical context but should not clutter the project root directory.

### Policy Rules

#### 1. **When to Create Temporary Reports**

Create a temporary report when:
- ✅ Performing **major cleanup operations** (e.g., file reorganization, archive creation)
- ✅ Making **significant documentation updates** (e.g., AGENTS.md, README.md overhaul)
- ✅ Executing **batch operations** affecting multiple files
- ✅ Implementing **environment changes** requiring documentation
- ✅ Completing **major refactoring** or code restructuring

Do NOT create reports for:
- ❌ Minor edits to single files
- ❌ Regular commits during development
- ❌ Routine bug fixes
- ❌ Daily work logs (use `archive/05_daily_logs/` instead)

#### 2. **Report Naming Convention**

```
<OPERATION>_COMPLETE.md          # For completed operations
<OPERATION>_SUMMARY.md           # For summary reports
<OPERATION>_<DATE>.md            # For date-specific reports
```

**Examples**:
- `CLEANUP_COMPLETE.md` ✅
- `AGENTS_UPDATE_COMPLETE.md` ✅
- `DEPENDENCY_UPDATE_2026-02-03.md` ✅
- `REFACTORING_SUMMARY.md` ✅
- `temp_notes.txt` ❌ (not descriptive)

#### 3. **Report Lifecycle**

```
┌─────────────────────────────────────────────────────────┐
│ Phase 1: Creation (During/After Operation)             │
│ - Create report in project root                        │
│ - Document operation details, before/after comparison  │
│ - Include file lists, statistics, verification steps   │
└─────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────┐
│ Phase 2: Review Period (1-7 days)                      │
│ - Keep in root for easy access and verification        │
│ - Review for accuracy and completeness                 │
│ - Update if additional information is needed           │
└─────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────┐
│ Phase 3: Archive (After Verification)                  │
│ - Move to archive/07_reports/                          │
│ - Update archive/07_reports/README.md                  │
│ - Update archive/README.md if needed                   │
└─────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────┐
│ Phase 4: Long-term Retention                           │
│ - Keep indefinitely for project history                │
│ - Reference when needed for similar operations         │
│ - Include in project documentation index               │
└─────────────────────────────────────────────────────────┘
```

#### 4. **Archiving Process**

**Step-by-step**:

```bash
# 1. Verify report is complete and accurate
cat <REPORT_NAME>.md

# 2. Move to archive directory
mv <REPORT_NAME>.md archive/07_reports/

# 3. Update archive/07_reports/README.md
# Add entry to "File Inventory" section with:
# - File name and size
# - Date created
# - Purpose/content summary
# - Current status

# 4. Verify file is archived
ls -lh archive/07_reports/<REPORT_NAME>.md

# 5. Update project documentation if needed
# - Update README.md if report is referenced
# - Update AGENTS.md if policy changes
```

**Example**:

```bash
# Archive cleanup report
mv CLEANUP_COMPLETE.md archive/07_reports/

# Verify
ls -lh archive/07_reports/CLEANUP_COMPLETE.md
# Output: -rw-r--r-- 1 user user 6.8K Feb 3 20:06 CLEANUP_COMPLETE.md
```

#### 5. **Report Content Guidelines**

Every temporary report should include:

```markdown
# [Operation Name] - Complete

**Date**: YYYY-MM-DD
**Duration**: X hours
**Status**: ✅ Completed / ⚠️ In Progress / ❌ Failed

---

## 📋 Summary

Brief 2-3 sentence summary of the operation.

---

## 🎯 Objectives

- Objective 1
- Objective 2
- ...

---

## 📊 Before/After Comparison

| Metric | Before | After | Change |
|--------|--------|-------|--------|
| Files in root | 37 | 6 | -84% |
| ...

---

## ✅ Completed Actions

1. Action 1 - Details
2. Action 2 - Details
3. ...

---

## 📁 Files Affected

- `file1.md` - Moved to archive/
- `file2.txt` - Deleted
- `file3.py` - Updated

---

## 🔍 Verification Steps

1. Verification step 1
2. Verification step 2
3. ...

---

## 📝 Notes

Any additional context, warnings, or future considerations.

---

**Report generated by**: AI Assistant / Human
**Last updated**: YYYY-MM-DD HH:MM
```

#### 6. **Storage Location**

**Primary location**: `archive/07_reports/`

**Organization**:
```
archive/07_reports/
├── README.md                       # Policy and file index
├── CLEANUP_COMPLETE.md             # Example report 1
├── AGENTS_UPDATE_COMPLETE.md       # Example report 2
└── [future_reports...]             # Future temporary reports
```

**Do NOT store reports in**:
- ❌ Project root (only temporarily, 1-7 days)
- ❌ `docs/` (for formal documentation only)
- ❌ `archive/06_temp_files/` (for deprecated files, not reports)
- ❌ Other archive subdirectories (each has specific purpose)

#### 7. **Reference and Discovery**

**Finding reports**:

```bash
# List all reports
ls -lt archive/07_reports/*.md

# Search for specific operation
grep -r "cleanup" archive/07_reports/

# View report
cat archive/07_reports/CLEANUP_COMPLETE.md

# Search by date
find archive/07_reports/ -name "*.md" -newermt "2026-02-01"
```

**Referencing in documentation**:

```markdown
For details on the cleanup operation, see:
`archive/07_reports/CLEANUP_COMPLETE.md`

For environment update history, see:
`archive/07_reports/AGENTS_UPDATE_COMPLETE.md`
```

### Examples of Proper Report Management

#### ✅ Good Example: Cleanup Report

```bash
# 1. Create report after cleanup
cat > CLEANUP_COMPLETE.md << EOF
# Project Cleanup - Complete
**Date**: 2026-02-03
...
EOF

# 2. Keep in root for 1 day for verification

# 3. After verification, archive
mv CLEANUP_COMPLETE.md archive/07_reports/

# 4. Update archive documentation
echo "### CLEANUP_COMPLETE.md (6.8 KB)" >> archive/07_reports/README.md
```

#### ✅ Good Example: Documentation Update

```bash
# 1. Create report after updating AGENTS.md
cat > AGENTS_UPDATE_COMPLETE.md << EOF
# AGENTS.md Update - Complete
**Date**: 2026-02-03
**Changes**: Environment versions, language translation
...
EOF

# 2. Review for 1-2 days

# 3. Archive when verified
mv AGENTS_UPDATE_COMPLETE.md archive/07_reports/
```

#### ❌ Bad Example: Not Following Policy

```bash
# Creating report with bad name
cat > temp.txt << EOF
...
EOF

# Leaving report in root indefinitely
# (report created 30 days ago, still in root)

# Deleting report without archiving
rm CLEANUP_COMPLETE.md  # ❌ Historical context lost!
```

### Benefits of This Policy

1. ✅ **Clean Root Directory**: Only essential files in project root
2. ✅ **Preserved History**: All operations documented and archived
3. ✅ **Easy Discovery**: Consistent naming and location
4. ✅ **Professional Organization**: Clear structure for maintenance
5. ✅ **Onboarding**: New developers can understand project evolution

### Compliance Checklist

Before archiving a temporary report, verify:

- [ ] Report follows naming convention (`<OPERATION>_COMPLETE.md`)
- [ ] Report includes all required sections (summary, objectives, actions, verification)
- [ ] Report has been reviewed for accuracy
- [ ] Report has been in root for 1-7 days (or immediate if verified)
- [ ] `archive/07_reports/README.md` has been updated with new entry
- [ ] Report has been moved to `archive/07_reports/`
- [ ] Old references to report (if any) have been updated
- [ ] Project documentation mentions the archived report if relevant

---

## 🛠️ Command Reference

### Jupyter Notebooks

```bash
# Activate environment first!
conda activate sentiment-analysis

# Start Jupyter Lab (recommended)
jupyter lab --port=8888 --no-browser --ip=0.0.0.0

# Start Jupyter Notebook
jupyter notebook --port=8889

# Convert notebook to Python script
jupyter nbconvert --to script notebooks/01_data_exploration.ipynb

# Clear all notebook outputs (before committing)
jupyter nbconvert --clear-output --inplace notebooks/*.ipynb
```

### Testing

```bash
# Activate environment
conda activate sentiment-analysis

# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html --cov-report=term-missing

# Run specific test file
pytest tests/test_data_loader.py -v

# Run specific test function
pytest tests/test_data_loader.py::test_load_imdb_data -v

# Run fast tests only (skip slow tests)
pytest -m "not slow" -v

# Run tests in parallel (4 workers)
pytest tests/ -n 4

# Run with verbose output and stop on first failure
pytest tests/ -v -x
```

### Code Quality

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
```

### Model Evaluation

```bash
# Activate environment
conda activate sentiment-analysis

# Evaluate single model
python -m src.evaluation.metrics --model models/final/bert.pt --test-data data/processed/test.csv

# Generate interpretability analysis
python -m src.interpretability.attention --model models/final/bert.pt --sample "This movie is excellent!"
python -m src.interpretability.lime_explainer --model models/final/bert.pt --num-samples 100
python -m src.interpretability.shap_explainer --model models/final/bert.pt --num-samples 100
```

---

## 📝 Code Style Guidelines

### Import Organization

Always organize imports in this order:

```python
# 1. Standard library imports
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any

# 2. Third-party library imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from transformers import BertTokenizer, BertForSequenceClassification
from sklearn.metrics import accuracy_score, f1_score

# 3. Local module imports
from src.data.loader import load_imdb_data
from src.data.preprocessing import clean_text
from src.models.bert import BertClassifier
from src.utils.config import Config
from src.utils.seed import set_seed
```

**Use isort to automatically organize**:
```bash
isort src/ tests/ --profile black --line-length 100
```

### Type Annotations

All functions must have complete type hints:

```python
from typing import Dict, List, Optional, Union
import torch
from torch.utils.data import DataLoader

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
        
    Example:
        >>> result = preprocess_text("Great <br/> movie!", max_length=128)
        >>> print(result['clean_text'])
        'great movie!'
    """
    if not text:
        raise ValueError("Text cannot be empty")
    
    clean_text = text.lower() if lowercase else text
    tokens = clean_text.split()
    
    return {
        'clean_text': clean_text,
        'tokens': tokens
    }
```

### Naming Conventions

Follow Python PEP 8 naming standards:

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

### Error Handling

Use custom exceptions and proper error handling:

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
    try:
        if not model_path.exists():
            raise ModelNotFoundError(f"Model checkpoint not found: {model_path}")
        
        checkpoint = torch.load(model_path, map_location=device)
        model = create_model(checkpoint['config'])
        model.load_state_dict(checkpoint['state_dict'])
        model.to(device)
        model.eval()
        
        return model
        
    except torch.cuda.OutOfMemoryError as e:
        raise GPUOutOfMemoryError("Try loading on CPU with device='cpu'") from e
    except Exception as e:
        raise RuntimeError(f"Model loading failed: {e}") from e
```

### Documentation Strings (Google Style)

All functions, classes, and modules must have comprehensive docstrings:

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
        >>> device = torch.device('cuda')
        >>> history = train_model(
        ...     model=model,
        ...     train_loader=train_loader,
        ...     val_loader=val_loader,
        ...     optimizer=optimizer,
        ...     epochs=3,
        ...     device=device
        ... )
        >>> print(f"Final val accuracy: {history['val_accuracy'][-1]:.4f}")
        
    Note:
        - Model checkpoints are saved to save_dir after each epoch
        - Best model (based on validation loss) is saved separately
        - Set RANDOM_SEED before calling for reproducibility
    """
    # Implementation here
    pass
```

---

## 📓 Jupyter Notebook Conventions

### Cell Organization Structure

Every notebook should follow this structure:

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

### Notebook Template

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
from transformers import BertTokenizer, BertForSequenceClassification, AdamW
from tqdm.auto import tqdm

# Local modules
from src.data.loader import load_imdb_data
from src.utils.seed import set_seed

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

# Device setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
```

### Reproducibility Requirements

Every notebook must ensure reproducibility:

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

### Before Committing Notebooks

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

### Data Processing

**Train/Val/Test Split (80/10/10)**:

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

### Model Training

**Checkpoint Saving Strategy**:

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

checkpoint_path = f'models/checkpoints/bert_epoch_{epoch}.pt'
torch.save(checkpoint, checkpoint_path)

# Save best model separately
if val_loss < best_val_loss:
    best_val_loss = val_loss
    torch.save(checkpoint, 'models/final/bert_best.pt')
```

**Learning Rate Scheduling**:

```python
from transformers import get_linear_schedule_with_warmup

# Calculate total training steps
total_steps = len(train_loader) * NUM_EPOCHS
warmup_steps = int(total_steps * 0.1)  # 10% warmup

# Create scheduler
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=warmup_steps,
    num_training_steps=total_steps
)

# Use in training loop
for batch in train_loader:
    # Forward, backward pass
    optimizer.step()
    scheduler.step()  # Update learning rate
    optimizer.zero_grad()
```

### Evaluation Metrics

**Comprehensive Metrics Calculation**:

```python
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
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
```

### Interpretability Analysis (PRIMARY FOCUS)

**Attention Visualization**:

```python
from src.interpretability.attention import extract_attention_weights, visualize_attention_heatmap

# Extract attention for a sample
sample_text = "This movie is absolutely excellent!"
inputs = tokenizer(sample_text, return_tensors='pt', return_attention_mask=True)
inputs = {k: v.to(device) for k, v in inputs.items()}

# Get attention weights
outputs = model(**inputs, output_attentions=True)
attentions = outputs.attentions  # (batch, num_heads, seq_len, seq_len)

# Visualize last layer attention
tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
visualize_attention_heatmap(
    attention=attentions[-1][0],  # Last layer
    tokens=tokens,
    save_path='results/interpretability/attention/example_positive.png'
)
```

**LIME Explanations**:

```python
from lime.lime_text import LimeTextExplainer

# Create LIME explainer
explainer = LimeTextExplainer(class_names=['negative', 'positive'])

# Define prediction function
def predict_proba(texts):
    inputs = tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors='pt')
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)
    
    return probs.cpu().numpy()

# Explain a prediction
explanation = explainer.explain_instance(
    text_instance=sample_review,
    classifier_fn=predict_proba,
    num_features=20,
    num_samples=1000  # Reduced to avoid OOM
)

# Save visualization
explanation.save_to_file('results/interpretability/lime/explanation.html')
```

**SHAP Values**:

```python
import shap

# Initialize SHAP explainer
shap_explainer = shap.Explainer(predict_proba, tokenizer)

# Calculate SHAP values
test_samples = test_data['review'].tolist()[:100]
shap_values = shap_explainer(test_samples)

# Summary plot
shap.summary_plot(shap_values, test_samples, show=False)
plt.savefig('results/interpretability/shap/summary_plot.png', dpi=300, bbox_inches='tight')
```

---

## 💻 PyTorch & Transformers Patterns

### Device Management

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
```

### DataLoader Configuration

```python
from torch.utils.data import DataLoader

# Create DataLoader with optimal settings
train_loader = DataLoader(
    train_dataset,
    batch_size=16,
    shuffle=True,
    num_workers=4,       # Parallel data loading
    pin_memory=True,     # Faster CPU->GPU transfer
    drop_last=True,      # Drop incomplete batch
    persistent_workers=True  # Keep workers alive
)

# For validation/test (no shuffle, larger batch)
val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=4,
    pin_memory=True
)
```

### Tokenizer Usage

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
    return_attention_mask=True
)

# Batch encoding (more efficient)
texts = ["Review 1", "Review 2", "Review 3"]
encoded = tokenizer(
    texts,
    padding=True,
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

### Model Save/Load

```python
from transformers import AutoModelForSequenceClassification

# Save Hugging Face model (recommended)
model.save_pretrained('models/final/bert')
tokenizer.save_pretrained('models/final/bert')

# Load Hugging Face model
model = AutoModelForSequenceClassification.from_pretrained('models/final/bert')
tokenizer = AutoTokenizer.from_pretrained('models/final/bert')

# Save custom PyTorch model
torch.save(model.state_dict(), 'models/final/custom_model.pt')

# Load custom PyTorch model
model = CustomModel()
model.load_state_dict(torch.load('models/final/custom_model.pt', map_location=device))
model.eval()
```

### Mixed Precision Training (AMP)

```python
from torch.cuda.amp import autocast, GradScaler

# Initialize gradient scaler
scaler = GradScaler()

# Training loop with mixed precision
model.train()
for batch in train_loader:
    inputs = {k: v.to(device) for k, v in batch.items()}
    
    optimizer.zero_grad()
    
    # Forward pass with autocast
    with autocast():
        outputs = model(**inputs)
        loss = outputs.loss
    
    # Backward pass with scaled gradients
    scaler.scale(loss).backward()
    
    # Gradient clipping
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    
    # Optimizer step with scaler
    scaler.step(optimizer)
    scaler.update()

# Mixed precision saves ~30-50% GPU memory
```

---

## 🔄 Project Workflow

### Development Timeline (Completed Jan 31 - Feb 3, 2026)

**Phase 1: Environment Setup** (Jan 31, Morning)
```
09:00-12:00  GPU compatibility issue encountered and resolved
             - PyTorch 2.5.1 → 2.10.0+cu130 for RTX 5070 Ti support
             - Environment rebuilt with Python 3.14.2
12:00-13:00  Environment verification
             - GPU operational
             - All dependencies installed
```

**Phase 2: Data Processing** (Jan 31, Afternoon)
```
13:00-15:00  Data exploration (Notebook 01)
             - 50K IMDB reviews analyzed
             - Length distribution, class balance
15:00-16:00  Data preprocessing (Notebook 02)
             - HTML cleaning, tokenization
             - 80/10/10 stratified split
             - 25K samples prepared
```

**Phase 3: Model Training** (Jan 31-Feb 2)
```
Jan 31, 16:00-20:30  BERT fine-tuning (Notebook 05)
                      - 3 epochs, 2 hours training
                      - Result: 93.04% accuracy ⭐
                      
Feb 2, 14:00-16:00   SVM baseline (Notebook 03)
                      - TF-IDF + Linear SVM
                      - Result: 87.64% accuracy
                      
Feb 2, 16:00-17:00   BiLSTM baseline (Notebook 04)
                      - 2 layers × 256 hidden
                      - Result: 85.48% accuracy (anomaly)
```

**Phase 4: Interpretability Analysis** (Feb 1, Night)
```
00:00-01:40  Attention visualization (Notebook 10)
             - 144 attention heads analyzed
             - 8 figures generated (1.9 MB)
             
01:40-02:01  LIME explanations (Notebook 11)
             - IPython error fixed
             - OOM issue solved
             - 6 files generated (5.0 MB)
             
02:01-02:07  SHAP analysis (Notebook 12)
             - 1000 samples analyzed
             - 2 figures generated (132 KB)
```

**Phase 5: Thesis Writing** (Feb 2, Full Day)
```
Chapter 1 (Introduction) - 3,200 words
Chapter 2 (Literature Review) - 6,500 words
Chapter 3 (Methodology) - 6,800 words
Chapter 4 (Implementation) - 5,800 words
Chapter 5 (Results) - 5,500 words
Chapter 6 (Interpretability) - 12,000 words ⭐
Chapter 7 (Conclusion) - 2,300 words

Total: 42,100 words, 7 chapters, 39 figures, 47 references
```

**Phase 6: Project Cleanup** (Feb 3)
```
- Documentation organized
- Historical files archived (41 files → archive/)
- Project structure finalized
- README and AGENTS.md updated
```

---

### Reproducing Results

```bash
# 1. Activate environment
conda activate sentiment-analysis
cd /path/to/sentiment-analysis2

# 2. Verify GPU
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"

# 3. Run notebooks in sequence
jupyter lab

# Execute in order:
# 01_data_exploration.ipynb
# 02_data_preprocessing.ipynb
# 03_svm_baseline.ipynb
# 04_lstm_baseline.ipynb
# 05_bert_finetuning.ipynb
# 10_attention_visualization.ipynb
# 11_lime_explanations.ipynb
# 12_shap_analysis.ipynb

# 4. Verify outputs
ls models/final/              # Should see svm_model.pkl, lstm_best.pt, bert_best.pt
ls results/metrics/           # Should see 3 JSON files
ls results/interpretability/  # Should see attention/, lime/, shap/ directories
```

---

### Extending Research

**Add New Models** (e.g., RoBERTa):

```bash
# 1. Review existing work
cat docs/tcc/THESIS_100_PERCENT_COMPLETE.md
cat PROJECT_STATUS.md

# 2. Create new notebook
cp notebooks/05_bert_finetuning.ipynb notebooks/06_roberta_finetuning.ipynb

# 3. Edit model configuration
# Change: MODEL_NAME = 'roberta-base'

# 4. Run notebook
jupyter lab notebooks/06_roberta_finetuning.ipynb

# 5. Update documentation
nano docs/tcc/chapters/chapter5_Experimental_Results.md

# 6. Run tests
pytest tests/ -v
```

**Test on New Datasets** (e.g., Yelp):

```bash
# 1. Add new data processing notebook
cp notebooks/02_data_preprocessing.ipynb notebooks/02b_yelp_preprocessing.ipynb

# 2. Update data paths and preprocessing logic

# 3. Retrain models on new data

# 4. Compare cross-dataset performance
```

---

## ✅ Quick Checklist for AI Agents

### Before Starting ANY Task

- [ ] **Activate conda environment**: `conda activate sentiment-analysis`
- [ ] **Verify environment**: `which python` (check path contains sentiment-analysis)
- [ ] **Read project status**: `cat PROJECT_STATUS.md`
- [ ] **Check completion**: Is this already done? Check `docs/tcc/THESIS_100_PERCENT_COMPLETE.md`
- [ ] **Understand phase**: Maintenance/Extension (NOT initial development)

### When Writing Code

- [ ] Set random seed (42) at the beginning
- [ ] Use type hints for all function definitions
- [ ] Write comprehensive docstrings (Google style)
- [ ] Import modules in correct order (stdlib → third-party → local)
- [ ] Use device management for all tensor operations
- [ ] Document all hyperparameters and configuration

### When Running Experiments

- [ ] Activate conda environment first
- [ ] Use GPU device management properly
- [ ] Save checkpoints after each training epoch
- [ ] Clear notebook outputs before committing
- [ ] Run code formatters (black, isort)
- [ ] Generate high-quality figures (300 DPI, PDF + PNG)
- [ ] Log all experiments systematically
- [ ] Run tests: `pytest tests/ -v`

### When Extending Research

- [ ] Review existing work in `docs/tcc/` and `archive/`
- [ ] Create new notebook (don't modify completed ones)
- [ ] Follow naming convention: `##_description.ipynb`
- [ ] Document new findings in thesis chapters
- [ ] Update `PROJECT_STATUS.md` with new results
- [ ] Run full test suite before committing

### When Documenting

- [ ] Update relevant thesis chapter in `docs/tcc/chapters/`
- [ ] Add figures to `results/` with proper naming
- [ ] Update comparison tables if needed
- [ ] Cite references properly
- [ ] Check for terminology consistency
- [ ] Verify all numbers match across documents

### Common Pitfalls to Avoid

- ❌ **DON'T** forget to activate conda environment (`sentiment-analysis`)
- ❌ **DON'T** modify completed notebooks without backup
- ❌ **DON'T** generate >1000 LIME samples (causes GPU OOM)
- ❌ **DON'T** use `show_in_notebook()` with LIME (IPython error)
- ❌ **DON'T** assume thesis needs to be rewritten (it's 100% complete!)
- ❌ **DON'T** delete files in `archive/` (historical record)
- ❌ **DON'T** use PyTorch < 2.10.0 (RTX 5070 Ti incompatibility)

### Thesis Submission Checklist

- [ ] Proofread all 7 chapters (5-6 hours estimated)
- [ ] Check hyperparameter consistency (Ch3 ↔ Ch4)
- [ ] Unify terminology throughout
- [ ] Verify all citations and references
- [ ] Cross-check all numbers (metrics, figures, tables)
- [ ] Generate PDF with Pandoc: `pandoc docs/tcc/chapters/*.md -o thesis.pdf`
- [ ] Verify formula rendering in PDF
- [ ] Check all figure references
- [ ] Prepare submission package (PDF + code + results)
- [ ] Write cover letter (Portuguese)

---

## 📞 Quick Reference

### Key File Locations

```
Most Comprehensive:     docs/tcc/THESIS_100_PERCENT_COMPLETE.md
Current Status:         PROJECT_STATUS.md
Quick Start:            QUICKSTART.md
Development History:    archive/
Models:                 models/final/
Results:                results/
Notebooks:              notebooks/
Thesis Chapters:        docs/tcc/chapters/
```

### Environment Verification

```bash
# Check conda environment
conda activate sentiment-analysis
which python  # Should show: .../miniconda3/envs/sentiment-analysis/bin/python

# Check versions
python --version          # 3.14.2
python -c "import torch; print(torch.__version__)"  # 2.10.0+cu130
python -c "import torch; print(torch.version.cuda)"  # 13.0

# Check GPU
nvidia-smi
python -c "import torch; print(torch.cuda.is_available())"  # True
python -c "import torch; print(torch.cuda.get_device_name(0))"  # RTX 5070 Ti
```

### Quick Commands

```bash
# Activate environment
conda activate sentiment-analysis

# Start Jupyter
jupyter lab --port=8888

# Run tests
pytest tests/ -v

# Format code
black src/ tests/ --line-length=100
isort src/ tests/

# Clear notebook outputs
jupyter nbconvert --clear-output --inplace notebooks/*.ipynb
```

---

**Last Updated**: February 3, 2026  
**Project Status**: ✅ Completed, ready for submission  
**Next Phase**: Proofreading → Advisor review → Defense preparation

**For Questions or Issues**: Refer to `archive/` for historical context and problem-solving records.

---

**End of AGENTS.md**
