# Research Notes - IMDB Sentiment Analysis TCC

> **Project**: Sentiment Classification with Interpretability Focus  
> **Start Date**: 2026-01-31

---

## 📋 Research Objectives

1. **Primary Goal**: Develop and analyze interpretable models for sentiment classification
2. **Secondary Goals**:
   - Compare traditional ML vs. deep learning approaches
   - Evaluate transformer-based models (BERT, RoBERTa, DistilBERT)
   - Conduct comprehensive interpretability analysis (attention, LIME, SHAP)

---

## 📊 Dataset Overview

- **Source**: Kaggle IMDB Dataset
- **Total Samples**: 50,000 labeled + 50,000 unlabeled
- **Train**: 25,000 labeled reviews
- **Test**: 25,000 labeled reviews
- **Classes**: Binary (0 = negative, 1 = positive)
- **Balance**: Check in notebook 01

---

## 🎯 Research Questions

1. How do transformer models (BERT, RoBERTa) compare to traditional ML for sentiment classification?
2. What patterns do attention mechanisms capture in sentiment analysis?
3. Which words/phrases are most important for sentiment prediction (LIME/SHAP)?
4. How robust are the models to adversarial perturbations?
5. What are the computational trade-offs between model accuracy and efficiency?

---

## 📝 Experiment Log

### 2026-01-31: Project Setup
- ✅ Created project structure
- ✅ Set up conda environment
- ✅ Configured AGENTS.md for AI assistants
- ⏳ TODO: Extract data and run EDA (notebook 01)

### [Date]: Data Exploration
- Key findings:
  - ...
- Issues encountered:
  - ...

### [Date]: Baseline Models
- SVM Results:
  - Accuracy: ...
  - F1-Score: ...
- LSTM Results:
  - ...

### [Date]: BERT Fine-tuning
- Configuration:
  - Learning rate: ...
  - Batch size: ...
  - Epochs: ...
- Results:
  - ...

### [Date]: Interpretability Analysis
- Attention patterns:
  - ...
- LIME insights:
  - ...
- SHAP findings:
  - ...

---

## 💡 Key Insights

### Model Performance
- (To be filled after experiments)

### Interpretability Findings
- (To be filled after analysis)

### Challenges and Solutions
- (Document issues and how they were resolved)

---

## 📚 References to Add

- [ ] BERT paper (Devlin et al., 2019)
- [ ] RoBERTa paper (Liu et al., 2019)
- [ ] LIME paper (Ribeiro et al., 2016)
- [ ] SHAP paper (Lundberg & Lee, 2017)
- [ ] Additional papers on sentiment analysis
- [ ] Papers on interpretability in NLP

---

## ✅ TODO List

### Data Preparation
- [ ] Run data exploration (notebook 01)
- [ ] Preprocess data (notebook 02)
- [ ] Create train/val/test splits
- [ ] Analyze class distribution

### Model Training
- [ ] Train SVM baseline (notebook 03)
- [ ] Train Random Forest baseline (notebook 03)
- [ ] Train LSTM (notebook 04)
- [ ] Fine-tune BERT (notebook 05)
- [ ] Fine-tune RoBERTa (notebook 06)
- [ ] Fine-tune DistilBERT (notebook 07)

### Evaluation
- [ ] Compare all models (notebook 09)
- [ ] Generate performance tables
- [ ] Create visualizations (confusion matrices, ROC curves)

### Interpretability (PRIMARY FOCUS)
- [ ] Attention visualization (notebook 10)
- [ ] LIME analysis (notebook 11)
- [ ] SHAP analysis (notebook 11)
- [ ] Adversarial robustness (notebook 12)
- [ ] Error analysis (notebook 13)
- [ ] Case studies

### Thesis Writing
- [ ] Introduction
- [ ] Literature review
- [ ] Methodology
- [ ] Results and discussion
- [ ] Interpretability analysis chapter
- [ ] Conclusions
- [ ] Format according to ABNT standards

---

## 🎓 TCC-Specific Notes

### ABNT Formatting Requirements
- (Document specific formatting rules)

### Figures for Thesis
- All figures at 300 DPI
- Export as PDF for LaTeX
- Include captions in Portuguese if required

### Tables for Thesis
- Export to LaTeX format
- Follow ABNT table formatting
- Include sources and notes

---

## 🔗 Useful Links

- [Hugging Face Transformers Docs](https://huggingface.co/docs/transformers/)
- [PyTorch Documentation](https://pytorch.org/docs/)
- [LIME Tutorial](https://marcotcr.github.io/lime/tutorials/)
- [SHAP Documentation](https://shap.readthedocs.io/)

---

**Last Updated**: 2026-01-31
