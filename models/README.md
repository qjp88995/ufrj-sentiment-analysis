# Model Files Directory

This directory contains trained models for IMDB sentiment classification.

## 📁 Directory Structure

```
models/
├── checkpoints/          # Training checkpoints (excluded from Git)
│   └── bert/            # BERT epoch checkpoints
├── final/               # Final trained models
│   ├── svm_model.pkl           ✅ In Git (79 KB)
│   ├── tfidf_vectorizer.pkl    ✅ In Git (369 KB)
│   ├── bert_sentiment/         ✅ Config only
│   ├── bert_best.pt            ⬇️ Download required (1.3 GB)
│   └── lstm_best.pt            ⬇️ Download required (57 MB)
└── README.md            # This file
```

---

## 🤖 Model Details

### SVM (Support Vector Machine)
- **File**: `svm_model.pkl` (79 KB) ✅
- **Vectorizer**: `tfidf_vectorizer.pkl` (369 KB) ✅
- **Status**: ✅ Included in repository
- **Accuracy**: 87.64%
- **F1-Score**: 0.8761
- **ROC-AUC**: 0.9524
- **Training Time**: < 1 minute
- **Inference**: CPU-friendly, very fast
- **Usage**:
  ```python
  import pickle
  
  # Load model
  with open('models/final/svm_model.pkl', 'rb') as f:
      svm_model = pickle.load(f)
  
  # Load vectorizer
  with open('models/final/tfidf_vectorizer.pkl', 'rb') as f:
      vectorizer = pickle.load(f)
  
  # Make prediction
  text = ["This movie is excellent!"]
  features = vectorizer.transform(text)
  prediction = svm_model.predict(features)
  ```

---

### BiLSTM (Bidirectional LSTM)
- **File**: `lstm_best.pt` (57 MB) ⬇️
- **Status**: ⬇️ Download required
- **Accuracy**: 85.48%
- **F1-Score**: 0.8540
- **ROC-AUC**: 0.9301
- **Training Time**: ~45 minutes (RTX 5070 Ti)
- **Download**: [Link to be added]
- **Alternative**: Retrain using `notebooks/04_lstm_baseline.ipynb`

---

### BERT (Bidirectional Encoder Representations from Transformers)
- **Weights**: `bert_best.pt` (1.3 GB) ⬇️
- **Config**: `models/final/bert_sentiment/` ✅ (Included)
- **Status**: Config in Git, weights download required
- **Accuracy**: 93.04% ⭐ (best performance)
- **F1-Score**: 0.9308
- **ROC-AUC**: 0.9812
- **Training Time**: ~2 hours (RTX 5070 Ti)
- **Download**: [Link to be added]
- **Alternative**: Retrain using `notebooks/05_bert_finetuning.ipynb`
- **Usage**:
  ```python
  from transformers import BertForSequenceClassification, BertTokenizer
  
  # Load model from config (if weights available)
  model = BertForSequenceClassification.from_pretrained('models/final/bert_sentiment')
  tokenizer = BertTokenizer.from_pretrained('models/final/bert_sentiment')
  
  # Make prediction
  text = "This movie is excellent!"
  inputs = tokenizer(text, return_tensors='pt', padding=True, truncation=True)
  outputs = model(**inputs)
  prediction = outputs.logits.argmax(dim=1)
  ```

---

## ❓ Why Are Model Weights Not in Git?

Large model files (*.pt) are excluded from Git because:

1. **GitHub limits**: Single file maximum 100 MB, repository recommended < 1 GB
2. **Clone performance**: 5.4 GB would take hours to clone
3. **Version control**: Git is designed for code, not large binaries
4. **Reproducibility**: Training scripts and configs are more important

---

## 📥 How to Get Models

### Option 1: Download Pre-trained Models (Quick)
**Coming soon**: Download script will be provided

### Option 2: Train Yourself (Recommended)

```bash
# Activate environment
conda activate sentiment-analysis

# Train all models (estimated 3 hours total)
bash scripts/train_all.sh

# Or train individually:
jupyter notebook notebooks/03_svm_baseline.ipynb      # ~1 minute
jupyter notebook notebooks/04_lstm_baseline.ipynb     # ~45 minutes
jupyter notebook notebooks/05_bert_finetuning.ipynb   # ~2 hours
```

---

## 📊 Model Comparison

| Model   | Accuracy | F1-Score | ROC-AUC | Size    | Training Time | In Git |
|---------|----------|----------|---------|---------|---------------|--------|
| SVM     | 87.64%   | 0.8761   | 0.9524  | 79 KB   | < 1 min       | ✅     |
| BiLSTM  | 85.48%   | 0.8540   | 0.9301  | 57 MB   | 45 min        | ❌     |
| BERT    | 93.04%   | 0.9308   | 0.9812  | 1.3 GB  | 2 hours       | ❌     |

---

## 🔧 Technical Details

### Training Environment
- **Python**: 3.14.2
- **PyTorch**: 2.10.0+cu130
- **CUDA**: 13.0
- **GPU**: NVIDIA GeForce RTX 5070 Ti (16GB)
- **Random Seed**: 42 (for reproducibility)

---

**Last Updated**: 2026-02-03  
**Project**: IMDB Sentiment Analysis TCC  
**Status**: ✅ Models trained and documented
