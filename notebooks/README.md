# Notebooks Directory

This directory contains Jupyter notebooks for data exploration, model training, and analysis.

## Notebook Organization

Notebooks are numbered sequentially to indicate execution order:

### Data Preparation (01-02)
- `01_data_exploration.ipynb`: Exploratory data analysis
- `02_data_preprocessing.ipynb`: Data cleaning and preparation

### Baseline Models (03-04)
- `03_baseline_traditional_ml.ipynb`: SVM, Random Forest baselines
- `04_lstm_baseline.ipynb`: LSTM/BiLSTM models

### Transformer Models (05-08)
- `05_bert_finetuning.ipynb`: BERT fine-tuning
- `06_roberta_finetuning.ipynb`: RoBERTa fine-tuning
- `07_distilbert_finetuning.ipynb`: DistilBERT fine-tuning
- `08_gpt2_classification.ipynb`: GPT-2 classification (exploratory)

### Analysis (09-14)
- `09_model_comparison.ipynb`: Performance comparison
- `10_interpretability_attention.ipynb`: ⭐ Attention visualization
- `11_interpretability_lime_shap.ipynb`: ⭐ LIME & SHAP analysis
- `12_interpretability_adversarial.ipynb`: ⭐ Adversarial robustness
- `13_error_analysis.ipynb`: Error case studies
- `14_final_results_visualization.ipynb`: Final results for thesis

## Notebook Conventions

Each notebook should include:
1. Title and overview (Markdown)
2. Objectives and research questions (Markdown)
3. Imports and setup (Code)
4. Configuration and random seed (Code)
5. Main analysis (alternating Code/Markdown)
6. Key findings (Markdown)
7. Conclusions and next steps (Markdown)
8. Save results and cleanup (Code)

## Before Committing

Always clear notebook outputs:
```bash
jupyter nbconvert --clear-output --inplace notebooks/*.ipynb
# OR
nbstripout notebooks/*.ipynb
```

## Running Notebooks

```bash
# Start Jupyter Lab
jupyter lab --port=8888

# Convert to script
jupyter nbconvert --to script notebooks/01_data_exploration.ipynb
```

## Notes

- All notebooks use RANDOM_SEED = 42 for reproducibility
- Results are saved to `../results/` directory
- Large outputs should be cleared before committing
