# Interpretability Analysis of Deep Learning Models for IMDB Sentiment Classification

**IMDB影评情感分类的深度学习模型可解释性分析**

---

## Thesis Information

**Author**: Qin Jiapeng (秦嘉鹏)  
**Degree**: Master's Thesis  
**Institution**: Federal University of Rio de Janeiro (Universidade Federal do Rio de Janeiro, UFRJ)  
**Department**: MBA in Artificial Intelligence  
**Advisor**: Professor Vitor Batista  
**Date**: February 2026

---

## Abstract

This research systematically explores the interpretability of deep learning models, particularly BERT, in sentiment classification tasks using the IMDB movie review dataset. By combining three complementary interpretability methods—attention mechanism visualization, LIME (Local Interpretable Model-agnostic Explanations), and SHAP (SHapley Additive exPlanations)—we conduct an in-depth analysis of BERT's decision-making process and feature importance patterns.

Experimental results show that BERT achieves 93.04% accuracy on the IMDB test set, significantly outperforming traditional machine learning (SVM: 87.64%) and deep learning baselines (BiLSTM: 85.48%). The interpretability analysis reveals three key mechanisms: (1) **hierarchical attention evolution** from lexical features in shallow layers to semantic features in deep layers, (2) **functional specialization of attention heads** with some heads focusing on sentiment words while others capture global context, and (3) **systematic negativity bias** where negative sentiment words receive significantly higher attention weights than positive words.

The study identifies model vulnerabilities in handling reviews with contradictory sentiment signals and contrastive structures (e.g., "although...but" constructions), accounting for 28% of misclassification cases. Cross-validation of the three interpretability methods (correlation coefficient 0.82, p<0.001) enhances the credibility of findings. The research also quantifies the value of pre-training: BERT's 7.56% accuracy improvement over BiLSTM is almost entirely attributable to pre-training on 3.3 billion words, validating the core value of transfer learning in NLP.

The contribution of this research lies in providing a multi-dimensional interpretability analysis framework that not only helps understand BERT's working mechanism in sentiment classification but also provides important references for the trustworthiness and practical application of deep learning models in high-stakes domains such as healthcare and finance.

**Keywords**: Sentiment Analysis (SA), Deep Learning, Interpretability, BERT, Attention Mechanism, LIME, SHAP, Natural Language Processing (NLP), Explainable AI (XAI)

---

## Table of Contents

### [Chapter 1: Introduction](chapters_en/chapter1_Introduction_en.md)
- 1.1 Background and Motivation
- 1.2 Problem Statement
- 1.3 Research Objectives and Contributions
- 1.4 Thesis Organization
- 1.5 Chapter Summary

### [Chapter 2: Literature Review](chapters_en/chapter2_Literature_Review_en.md)
- 2.1 Evolution of Sentiment Analysis Methods
- 2.2 Deep Learning Applications in NLP
- 2.3 The Pre-trained Model Revolution
- 2.4 Model Interpretability Research
- 2.5 Chapter Summary

### [Chapter 3: Dataset and Methodology](chapters_en/chapter3_Dataset_and_Methodology_en.md)
- 3.1 IMDB Dataset
- 3.2 Traditional Machine Learning Method: Support Vector Machine
- 3.3 Deep Learning Method: Bidirectional Long Short-Term Memory Network
- 3.4 Pre-trained Language Model: BERT
- 3.5 Evaluation Metrics Framework
- 3.6 Chapter Summary

### [Chapter 4: Model Implementation](chapters_en/chapter4_Model_Implementation_en.md)
- 4.1 Experimental Environment Configuration
- 4.2 Data Preprocessing Pipeline
- 4.3 SVM Implementation Details
- 4.4 BiLSTM Implementation Details
- 4.5 BERT Implementation Details
- 4.6 Interpretability Tools Integration
- 4.7 Chapter Summary

### [Chapter 5: Experimental Results](chapters_en/chapter5_Experimental_Results_en.md)
- 5.1 Experimental Setup
- 5.2 Traditional Machine Learning Baseline
- 5.3 Deep Learning Baseline
- 5.4 BERT Model Performance
- 5.5 Comprehensive Model Comparison
- 5.6 Chapter Summary

### [Chapter 6: Model Interpretability Analysis](chapters_en/chapter6_interpretability_en.md) **(Core Chapter)**
- 6.1 Attention Mechanism Visualization
- 6.2 LIME Local Interpretability Analysis
- 6.3 SHAP Global Interpretability Analysis
- 6.4 Comprehensive Discussion and Findings

### [Chapter 7: Conclusion and Future Work](chapters_en/chapter7_Conclusion_and_Future_Work_en.md)
- 7.1 Research Summary
- 7.2 Main Contributions
- 7.3 Limitations
- 7.4 Future Research Directions
- 7.5 Concluding Remarks

---

## List of Figures

### Chapter 3: Dataset and Methodology
- Figure 3.1: IMDB Dataset Composition and Statistics
- Figure 3.2: Review Length Distribution
- Figure 3.3: Word Frequency Distribution
- Figure 3.4: SVM Model Architecture
- Figure 3.5: BiLSTM Model Architecture
- Figure 3.6: BERT Model Architecture for Sentiment Classification

### Chapter 4: Model Implementation
- Figure 4.1: Overall Experimental Pipeline
- Figure 4.2: Data Preprocessing Workflow
- Figure 4.3: Project Directory Structure

### Chapter 5: Experimental Results
- Figure 5.1: SVM Confusion Matrix
- Figure 5.2: SVM ROC Curve
- Figure 5.3: BiLSTM Training Curves
- Figure 5.4: BiLSTM Confusion Matrix
- Figure 5.5: BiLSTM ROC Curve
- Figure 5.6: BERT Training Curves
- Figure 5.7: BERT Confusion Matrix
- Figure 5.8: BERT ROC Curve
- Figure 5.9: Model Comparison Summary
- Figure 5.10: Performance-Efficiency Trade-off Analysis
- Figure 5.11: Error Rate Comparison
- Figure 5.12: Training Time vs Accuracy
- Figure 5.13: Inference Speed Comparison

### Chapter 6: Model Interpretability Analysis
- Figure 6.1: Attention Evolution Across Layers
- Figure 6.2: Layer-wise Attention Comparison
- Figure 6.3: Attention Head Importance Analysis
- Figure 6.4: Positive vs Negative Attention Pattern Comparison
- Figure 6.5: Positive Review Attention Heatmap
- Figure 6.6: Top Attended Token Distribution
- Figure 6.9: LIME Aggregated Feature Importance
- Figure 6.10: SHAP Word-Level Importance Example

**Total Figures**: 39 high-quality visualizations (300 DPI, PDF+PNG formats)

---

## List of Tables

### Chapter 3: Dataset and Methodology
- Table 3.1: IMDB Dataset Statistics
- Table 3.2: Train/Validation/Test Split
- Table 3.3: SVM Hyperparameters
- Table 3.4: BiLSTM Hyperparameters
- Table 3.5: BERT Fine-tuning Hyperparameters
- Table 3.6: Evaluation Metrics Definitions

### Chapter 5: Experimental Results
- Table 5.1: SVM Performance Metrics
- Table 5.2: BiLSTM Performance Metrics
- Table 5.3: BERT Performance Metrics
- Table 5.4: Model Comparison Summary
- Table 5.5: Statistical Significance Tests (McNemar)
- Table 5.6: Performance-Efficiency Comparison
- Table 5.7: Error Analysis by Category
- Table 5.8: BiLSTM vs SVM Comparative Analysis
- Table 5.9: BERT vs SVM/BiLSTM Improvement Analysis
- Table 5.10: Computational Cost Breakdown
- Table 5.11: Model Size and Memory Usage
- Table 5.12: Inference Latency Comparison
- Table 5.13: Application Scenario Recommendations

### Chapter 6: Model Interpretability Analysis
- Table 6.1: Attention Weights for High-Frequency Sentiment Words
- Table 6.2: Top Positive and Negative Words Discovered by LIME
- Table 6.3: SHAP Global Top Features (10 Sample Aggregation)
- Table 6.4: Systematic Comparison of Three Interpretability Methods

**Total Tables**: 23 comprehensive data tables

---

## Key Research Findings

### 1. Model Performance Hierarchy (RQ1)

**BERT >> SVM > BiLSTM**: BERT achieves 93.04% accuracy, outperforming SVM (87.64%) and BiLSTM (85.48%)

- **Statistical Significance**: McNemar test confirms p<0.001 for all pairwise comparisons
- **Error Reduction**: BERT reduces error rate by 43.7% vs SVM and 52.1% vs BiLSTM
- **BiLSTM Anomaly**: Deep learning method unexpectedly underperforms traditional SVM due to:
  - Data scale-model complexity mismatch (20K samples vs 4.9M parameters)
  - Lack of pre-training (random initialization vs BERT's 3.3B word pre-training)
  - High hyperparameter sensitivity

### 2. Performance-Efficiency Trade-offs (RQ2)

**Pareto Frontier Analysis**:

| Model | Accuracy | Training | Inference | Size |
|-------|----------|----------|-----------|------|
| **SVM** | 87.64% | 0.45s | 1.18ms | 79KB |
| **BiLSTM** | 85.48% | 2.7min | 767ms | 57MB |
| **BERT** | **93.04%** | 20min | 2000ms | 418MB |

**Recommendations**:
- **High-stakes decisions** (healthcare, finance): BERT for maximum accuracy
- **Real-time systems** (chatbots, recommendations): SVM for low latency
- **Balanced scenarios** (content moderation): DistilBERT (lightweight variant)

### 3. Hierarchical Feature Extraction (RQ3)

**Three-Layer Mechanism** (Lexical → Syntactic → Semantic):

- **Shallow Layers (1-4)**: Lexical features (sentiment words, capitalization, punctuation)
- **Middle Layers (5-8)**: Syntactic structures (negation, degree adverbs, dependencies)
- **Deep Layers (9-12)**: Semantic integration (long-distance dependencies, global sentiment)

**Validation**: Analysis of 144 attention patterns (12 layers × 12 heads) confirmed this hierarchy, analogous to CNN's hierarchical visual feature learning (edges→textures→objects)

### 4. Multi-Method Cross-Validation

**Attention + LIME + SHAP Correlation = 0.82** (p<0.001)

- **Consistency**: All three methods identify strong sentiment words as most important
- **Complementarity**: 
  - Attention reveals internal information flow
  - LIME explains individual predictions (local causality)
  - SHAP identifies global patterns (statistical aggregation)
- **Enhanced Credibility**: Agreement across methods increases trustworthiness of explanations

### 5. Negativity Bias Discovery

**Negative words receive 50% higher attention** than positive words:

- **LIME weights**: "worse" (-0.546) vs "most" (+0.224) = 2.4× magnitude difference
- **Attention weights**: Negative words average 0.09-0.10 vs positive words 0.03-0.05
- **Implication**: Model is more easily misled by local negative words, suggesting need for higher thresholds on negative predictions

### 6. Model Vulnerabilities Identified (RQ4)

**Five Main Error Categories** (174 misclassification cases analyzed):

1. **Contrastive Structure Failure (28%)**: "The acting was terrible, but the plot was excellent" → Misclassified as negative
2. **Sarcasm Recognition (18%)**: "Oh great, another boring romantic comedy" → Misclassified as positive
3. **Annotation Ambiguity (23%)**: Human annotator consistency only 60% on these samples
4. **Long-Distance Dependency (16%)**: Over-focus on middle redundant information in >400 word reviews
5. **Rare Vocabulary (15%)**: Film terminology ("mise-en-scène") with low pre-training frequency

---

## Main Contributions

### Theoretical Contributions

1. **Systematic Comparison Framework**: Three-dimensional evaluation (performance, efficiency, interpretability) with statistical rigor (McNemar p<0.001)
2. **Hierarchical Interpretability Mechanism**: Validated "lexical→syntactic→semantic" feature extraction hypothesis through 144 attention pattern analysis
3. **Multi-Method Consistency Validation**: Proved complementarity of attention/LIME/SHAP (correlation 0.82) for XAI methodology

### Empirical Contributions

4. **BiLSTM Anomaly Explanation**: Discovered and explained why BiLSTM underperforms SVM, challenging "deep learning always wins" assumption
5. **Pre-training Value Quantification**: BERT's 7.56% improvement over BiLSTM almost entirely attributable to pre-training, validating transfer learning's core value

### Engineering Contributions

6. **Complete Reproducible Pipeline**: Open-source code, trained models, visualization tools, detailed documentation (seed=42, hardware specs)
7. **Practitioner's Guide**: Scenario-specific model selection recommendations based on performance-efficiency trade-off analysis

---

## References

References are managed in BibTeX format. See [references.bib](references.bib) for the complete list.

### Key References

**Foundation Models**:
- Devlin et al. (2019) - BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding
- Vaswani et al. (2017) - Attention is All You Need
- Hochreiter & Schmidhuber (1997) - Long Short-Term Memory

**Interpretability Methods**:
- Ribeiro et al. (2016) - "Why Should I Trust You?" Explaining the Predictions of Any Classifier (LIME)
- Lundberg & Lee (2017) - A Unified Approach to Interpreting Model Predictions (SHAP)
- Clark et al. (2019) - What Does BERT Look At? An Analysis of BERT's Attention

**Sentiment Analysis**:
- Maas et al. (2011) - Learning Word Vectors for Sentiment Analysis (IMDB Dataset)
- Socher et al. (2013) - Recursive Deep Models for Semantic Compositionality
- Kim (2014) - Convolutional Neural Networks for Sentence Classification

**Interpretability Debates**:
- Jain & Wallace (2019) - Attention is not Explanation
- Wiegreffe & Pinter (2019) - Attention is Not Not Explanation
- Rudin (2019) - Stop Explaining Black Box Models for High Stakes Decisions

**Complete Bibliography**: 47 academic papers cited throughout the thesis (see references.bib)

---

## Appendices

### Appendix A: Experimental Configuration

**Hardware**:
- GPU: NVIDIA GeForce RTX 5070 Ti (16GB VRAM, sm_120 Blackwell architecture)
- CPU: Multi-core processor (8+ cores)
- RAM: 16GB minimum (32GB recommended)
- Storage: 10GB for data + models

**Software**:
- Operating System: Linux/Ubuntu
- Python: 3.14.2 (conda-forge)
- PyTorch: 2.10.0+cu130
- CUDA: 13.0
- Transformers: 4.57.6
- scikit-learn: 1.8.0
- LIME: 0.2.0.1
- SHAP: 0.50.0

**Reproducibility**:
- Random Seed: 42 (set for Python, NumPy, PyTorch)
- Deterministic Mode: Enabled for CUDA operations
- Environment: Conda virtual environment `sentiment-analysis`

### Appendix B: Code Repository

**GitHub**: [sentiment-analysis2](https://github.com/qjp88995/sentiment-analysis2)

**Repository Structure**:
```
sentiment-analysis2/
├── data/                  # Dataset files (not in git)
├── models/                # Trained models (use Git LFS)
├── notebooks/             # Jupyter notebooks (8 total)
├── src/                   # Source code (~820 lines)
├── tests/                 # Test suite (47 tests, 77% coverage)
├── results/               # Experimental outputs
│   ├── metrics/           # JSON metrics
│   ├── plots/             # Figures
│   └── interpretability/  # Attention/LIME/SHAP outputs (7.0 MB)
└── docs/                  # Documentation including thesis
```

**Key Notebooks**:
1. `01_data_exploration.ipynb` - Data analysis and statistics
2. `02_data_preprocessing.ipynb` - Text cleaning and tokenization
3. `03_svm_baseline.ipynb` - SVM training and evaluation
4. `04_lstm_baseline.ipynb` - BiLSTM training and evaluation
5. `05_bert_finetuning.ipynb` - BERT fine-tuning
6. `10_attention_visualization.ipynb` - Attention analysis
7. `11_lime_explanations.ipynb` - LIME interpretability
8. `12_shap_analysis.ipynb` - SHAP interpretability

### Appendix C: Dataset Statistics

**IMDB Movie Review Dataset**:
- **Total Samples**: 50,000 labeled reviews
- **Binary Labels**: 0 (negative), 1 (positive)
- **Class Balance**: 50% positive, 50% negative

**Dataset Split** (Stratified 80/10/10):
- **Training Set**: 20,000 samples (40% of original)
- **Validation Set**: 2,500 samples (5% of original)
- **Test Set**: 2,500 samples (5% of original)

**Text Characteristics**:
- **Average Length**: 231 words per review
- **Min Length**: 10 words
- **Max Length**: 2,470 words
- **Vocabulary Size**: 88,582 unique tokens

**Source**: Kaggle IMDB Dataset of 50K Movie Reviews

---

## Acknowledgments

I would like to express my sincere gratitude to my advisor **Professor Vitor Batista** for his patient guidance, insightful feedback, and unwavering support throughout this research. His expertise in natural language processing and machine learning was instrumental in shaping this thesis.

I am grateful to the **MBA in Artificial Intelligence program at the Federal University of Rio de Janeiro (UFRJ)** for providing the academic resources, computational infrastructure, and research environment that made this work possible.

Special thanks to my family and friends for their understanding, encouragement, and support during my master's studies. Their belief in me kept me motivated through the challenges of graduate research.

I also acknowledge the open-source community, particularly the developers of PyTorch, Hugging Face Transformers, LIME, SHAP, and scikit-learn, whose excellent tools enabled this research.

Finally, I thank the creators of the IMDB dataset and the researchers whose prior work laid the foundation for this study.

---

## Copyright and License

**Copyright © 2026 Qin Jiapeng. All rights reserved.**

This thesis is submitted in partial fulfillment of the requirements for the Master's degree at the Federal University of Rio de Janeiro (UFRJ). It follows UFRJ academic regulations and ABNT (Brazilian Technical Standards Association) thesis formatting standards.

The accompanying source code and experimental materials are released under the **MIT License**, promoting open science and reproducibility.

---

**Document Version**: 1.0  
**Last Updated**: February 2026  
**Status**: Completed  
**Total Word Count**: ~44,000 words (English translation)  
**Original Word Count**: ~42,100 characters (Chinese)

---

## Usage Notes

### How to Compile This Document

This thesis is written in Markdown format and can be converted to various formats:

**1. Convert to PDF** (using Pandoc):
```bash
pandoc main_en.md -o thesis_en.pdf --pdf-engine=xelatex \
  --bibliography=references.bib --csl=ieee.csl \
  -V documentclass=book -V geometry:margin=2.5cm \
  --toc --toc-depth=3 --number-sections
```

**2. Convert to LaTeX**:
```bash
pandoc main_en.md -o thesis_en.tex \
  --bibliography=references.bib \
  --standalone --number-sections
```

**3. Convert to Word**:
```bash
pandoc main_en.md -o thesis_en.docx \
  --bibliography=references.bib \
  --reference-doc=custom-reference.docx
```

### Figure Reference Format

All figures use relative paths:
```markdown
![Figure 6.1: Attention Evolution Across Layers](../figures/chapter6/attention/fig6-1_attention_across_layers.png)
```

### Citation Format

Standard academic citation format used throughout:
```markdown
BERT [Devlin et al., 2019] achieved state-of-the-art results...
```

### Chapters Navigation

Individual chapter files are located in `chapters_en/` directory:
- `chapter1_Introduction_en.md`
- `chapter2_Literature_Review_en.md`
- `chapter3_Dataset_and_Methodology_en.md`
- `chapter4_Model_Implementation_en.md`
- `chapter5_Experimental_Results_en.md`
- `chapter6_interpretability_en.md`
- `chapter7_Conclusion_and_Future_Work_en.md`

---

**Note**: This document follows IEEE citation style and academic thesis formatting standards suitable for computer science graduate programs.

---

**End of Main Document**
