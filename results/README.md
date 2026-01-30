# Results Directory

This directory contains all experimental results, metrics, and visualizations.

## Structure

- **metrics/**: Evaluation metrics in JSON/CSV format
  - Model performance metrics (accuracy, F1, etc.)
  - Comparison tables
  
- **plots/**: Visualizations and figures
  - Training curves
  - Confusion matrices
  - ROC curves
  - Model comparison plots
  
- **logs/**: Training and evaluation logs
  - Console outputs
  - TensorBoard logs
  - WandB logs
  
- **interpretability/**: Interpretability analysis results (PRIMARY FOCUS)
  - **attention_maps/**: Attention visualization images
  - **lime_explanations/**: LIME HTML explanations
  - **shap_values/**: SHAP analysis plots and data
  - **case_studies/**: Detailed case study reports

## File Naming Convention

```
{model}_{metric/plot_type}_{timestamp}.{ext}

Examples:
- bert_metrics_20260131.json
- roberta_confusion_matrix_20260131.png
- lstm_training_history_20260131.pdf
```

## Usage

```python
import json
import pandas as pd

# Load metrics
with open('results/metrics/bert_metrics.json', 'r') as f:
    metrics = json.load(f)

# Load comparison table
comparison = pd.read_csv('results/metrics/model_comparison.csv')
```

## Export for TCC Thesis

- Figures should be exported as PDF (300 DPI) for LaTeX
- Tables should be exported as LaTeX format
- All results should include timestamp and reproducibility info
