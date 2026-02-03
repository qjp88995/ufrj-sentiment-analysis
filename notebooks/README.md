# Jupyter Notebooks - Execution Guide

**IMDB Sentiment Analysis TCC Project**

This directory contains Jupyter notebooks for the complete analysis pipeline.

---

## 📓 **Notebooks Overview**

### **01_data_exploration.ipynb** ✅ Ready
**Objective**: Explore and understand the IMDB dataset
- Load raw data (25,000 labeled reviews)
- Analyze class distribution
- Review length statistics
- Data quality checks
- Generate visualization plots

**Expected Time**: 10-15 minutes  
**Output**: Dataset statistics, plots in `results/plots/01_data_exploration/`

---

### **02_data_preprocessing.ipynb** ✅ Ready
**Objective**: Clean data and create train/val/test splits
- Text cleaning (HTML, URLs removal)
- Split data (80% / 10% / 10%)
- Save processed datasets
- Generate preprocessing report

**Expected Time**: 15-20 minutes  
**Output**: 
- `data/processed/train.csv` (20,000 samples)
- `data/processed/val.csv` (2,500 samples)
- `data/processed/test.csv` (2,500 samples)

---

### **03_baseline_svm.ipynb** ⏳ To be created
**Objective**: Train SVM baseline model
- TF-IDF vectorization
- SVM classifier training
- Performance evaluation

---

### **04_baseline_lstm.ipynb** ⏳ To be created
**Objective**: Train LSTM/BiLSTM model
- Word embedding
- LSTM architecture
- GPU-accelerated training

---

### **05_bert_finetuning.ipynb** ✅ Completed
**Objective**: Fine-tune BERT for sentiment classification
- Load pre-trained BERT
- Fine-tune on IMDB data
- GPU acceleration (~65 minutes)
- **Result**: 93.04% test accuracy

**Expected Time**: 60-70 minutes  
**Output**: 
- `models/final/bert_sentiment/` (HuggingFace format)
- `models/final/bert_best.pt` (PyTorch checkpoint)
- Performance metrics and plots

---

### **10_attention_visualization.ipynb** ✅ Ready
**Objective**: BERT attention mechanism visualization (TCC Chapter 6)
- Multi-layer attention heatmaps
- CLS token attention analysis
- Top attended tokens
- Positive vs negative comparison
- Matplotlib-based high-quality plots

**Expected Time**: 30-40 minutes  
**Output**: Attention visualizations in `results/interpretability/attention/`

---

### **11_lime_explanations.ipynb** ✅ Ready
**Objective**: Local interpretability with LIME (TCC Chapter 6)
- LIME explanations for predictions
- Positive/negative sample analysis
- Misclassified cases study
- Feature importance aggregation

**Expected Time**: 40-50 minutes  
**Output**: LIME reports and plots in `results/interpretability/lime/`

---

### **12_shap_analysis.ipynb** ✅ Ready
**Objective**: Global interpretability with SHAP (TCC Chapter 6)
- Global feature importance
- Word-level contribution analysis
- SHAP value visualization
- Model behavior understanding

**Expected Time**: 30-40 minutes  
**Output**: SHAP analysis in `results/interpretability/shap/`

---

## 🚀 **How to Run**

### **1. Start Jupyter Lab**
```bash
conda activate sentiment-analysis
cd /home/calf/research/sentiment-analysis2
jupyter lab --port=8888
```

### **2. Execute Notebooks in Order**
- Run notebooks sequentially (01 → 02 → 03 → ...)
- Each notebook depends on outputs from previous ones

### **3. Restart Kernel if Needed**
```
Kernel → Restart Kernel and Run All Cells
```

---

## ⚡ **GPU Acceleration**

All deep learning notebooks (LSTM, BERT) will use GPU by default:
- RTX 5070 Ti (17.09 GB)
- CUDA 13.0
- 12-24x speedup vs CPU

**Performance**:
- BERT training: ~30-60 minutes (3 epochs)
- LSTM training: ~30 minutes

---

## 📊 **Current Results**

**Completed**:
- ✅ Data exploration and preprocessing (01-02)
- ✅ BERT model training (05) - 93.04% accuracy
- ✅ Processed datasets (train/val/test)
- ✅ Trained BERT model saved

**Ready to Run**:
- 🔄 Interpretability analysis (10-12) - TCC Chapter 6 core content

**To Be Created**:
- ⏳ SVM baseline (03)
- ⏳ LSTM baseline (04)
- ⏳ Model comparison (09)

---

## 🎓 **For TCC Thesis**

All plots are saved at 300 DPI (PDF + PNG) for thesis inclusion.

**Key directories**:
- `results/plots/` - All visualizations
- `results/metrics/` - Statistics and reports
- `data/processed/` - Clean datasets

---

**Status**: 
- 01-02: ✅ Executed successfully
- 05: ✅ Executed successfully (93.04% accuracy)
- 10-12: ✅ Ready to run (interpretability analysis)
- 03-04: ⏳ To be created (baselines)

**Last Updated**: 2026-02-01
