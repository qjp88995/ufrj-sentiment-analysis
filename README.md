# IMDB Sentiment Analysis - TCC (Final Thesis)

> **Focus**: Interpretability Research in Deep Learning Models for Sentiment Classification

This repository contains the code and experiments for a Master's thesis on IMDB movie review sentiment classification, with a strong emphasis on model interpretability and explainability.

## 📚 Project Overview

**Objective**: Compare multiple machine learning and deep learning approaches for binary sentiment classification on IMDB reviews, with comprehensive interpretability analysis using attention visualization, LIME, SHAP, and adversarial testing.

**Dataset**: 
- 50,000 labeled IMDB movie reviews (25k train, 25k test)
- Binary classification: Positive (1) vs Negative (0)
- Additional 50k unlabeled reviews for semi-supervised learning (future work)
- Source: Kaggle IMDB Dataset (see `data/README.md`)

**Models Implemented**:
1. **Traditional ML**: SVM (TF-IDF baseline) - 87.64% accuracy
2. **BiLSTM**: Bidirectional LSTM baseline - 85.48% accuracy
3. **BERT**: Fine-tuned BERT-base-uncased - 93.04% accuracy

**Research Priorities**:
1. 🔍 **Interpretability** (Primary focus)
   - Attention mechanism visualization
   - LIME explanations
   - SHAP values analysis
   - Adversarial robustness testing
   
2. 📊 **Performance Comparison**
   - Accuracy, Precision, Recall, F1-Score
   - ROC-AUC analysis
   - Confusion matrices
   
3. 🎯 **Comprehensive Evaluation**
   - Error analysis
   - Case studies
   - Qualitative assessment

4. ⚡ **Computational Efficiency** (Secondary)
   - Training time
   - Inference speed
   - Memory usage

## 🛠️ Setup

**环境状态**: ✅ **GPU完全可用** (2026-01-31更新)  
**配置**: Python 3.14.2 + PyTorch 2.10.0+cu130 + RTX 5070 Ti

### Prerequisites
- Conda package manager
- NVIDIA GPU with CUDA 13.1 support (tested on RTX 5070 Ti 16GB)
- 32GB+ RAM recommended
- ~50GB disk space

### Installation

1. **Clone the repository** (or navigate to project directory)
   ```bash
   cd sentiment-analysis2
   ```

2. **Create conda environment**
   ```bash
   conda env create -f environment.yml
   conda activate sentiment-analysis
   ```

   Or use the setup script:
   ```bash
   bash scripts/setup_env.sh
   ```

3. **Extract data**
   ```bash
   bash scripts/extract_data.sh
   ```

4. **Verify GPU setup**
   ```bash
   python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU\"}')"
   ```

   Expected output:
   ```
   CUDA: True
   GPU: NVIDIA GeForce RTX 5070 Ti
   ```

## 📂 Project Structure

```
sentiment-analysis2/
├── AGENTS.md                 # Comprehensive guide for AI coding agents
├── README.md                 # This file
├── notebooks/                # Jupyter notebooks for experiments
│   ├── 01_data_exploration.ipynb
│   ├── 05_bert_finetuning.ipynb
│   ├── 10_interpretability_attention.ipynb
│   └── ...
├── src/                      # Reusable Python modules
│   ├── data/                 # Data loading and preprocessing
│   ├── models/               # Model definitions
│   ├── training/             # Training utilities
│   ├── evaluation/           # Metrics and visualization
│   ├── interpretability/     # Interpretability tools (LIME, SHAP, attention)
│   └── utils/                # Helper functions
├── tests/                    # pytest tests
├── data/                     # Dataset directory
│   ├── README.md            # Dataset description
│   ├── raw/                 # Original data (extracted from .zip files)
│   └── processed/           # Preprocessed data
├── models/                   # Trained models and checkpoints
│   ├── checkpoints/         # Training checkpoints
│   └── final/               # Final trained models
└── results/                  # Experiment results
    ├── metrics/             # Evaluation metrics (JSON/CSV)
    ├── plots/               # Visualizations (PNG/PDF)
    └── interpretability/    # Interpretability analysis results
        ├── attention_maps/
        ├── lime_explanations/
        ├── shap_values/
        └── case_studies/
```

## 🚀 Quick Start

### Get Model Files

⚠️ **Important**: Large model files (*.pt) are not included in this repository due to GitHub size limits.

**Option 1: Download Pre-trained Models** (Quick Start)
```bash
# Download script coming soon
bash scripts/download_models.sh
```

**Option 2: Train Models Yourself** (Recommended for Reproducibility)
```bash
conda activate sentiment-analysis
bash scripts/train_all.sh  # ~3 hours total on RTX 5070 Ti
```

See [models/README.md](./models/README.md) for detailed instructions.

### Run Jupyter Lab
```bash
jupyter lab --port=8888
```

### Train a model
```bash
# Train BERT
python -m src.training.trainer --model bert --epochs 3 --batch-size 16

# Train all models
bash scripts/train_all.sh
```

### Run tests
```bash
# Quick tests
pytest -m "not slow" -v

# Full test suite with coverage
pytest tests/ --cov=src --cov-report=html
```

### Code formatting
```bash
# Format code
black src/ tests/ scripts/*.py

# Sort imports
isort src/ tests/

# Lint
flake8 src/ tests/

# All quality checks at once
bash scripts/lint_all.sh
```

## 📊 Results

Results and visualizations are saved in `results/`:
- **Metrics**: `results/metrics/` (JSON, CSV)
- **Plots**: `results/plots/` (PNG, PDF)
- **Interpretability**: `results/interpretability/`
  - Attention maps
  - LIME explanations (HTML)
  - SHAP values (plots)
  - Case studies

## 📖 Documentation

- **[AGENTS.md](./AGENTS.md)**: Comprehensive guide for AI coding agents working on this project
- **[PROJECT_STATUS.md](./PROJECT_STATUS.md)**: Current project status and completion summary
- **[data/README.md](./data/README.md)**: Dataset description
- **[docs/tcc/](./docs/tcc/)**: Thesis chapters and documentation
- **[archive/](./archive/)**: Development history and archived files

## 🧪 Reproducibility

All experiments use fixed random seeds for reproducibility:
- **Random Seed**: 42
- **Python**: 3.14.2
- **PyTorch**: 2.10.0+cu130
- **CUDA**: 13.0
- **GPU**: NVIDIA RTX 5070 Ti 16GB

To reproduce results:
1. Follow setup instructions above
2. Activate conda environment: `conda activate sentiment-analysis`
3. Run notebooks in order (01, 02, 03, 04, 05, 10, 11, 12)
4. All random seeds are set automatically

## 🎓 TCC Thesis Notes

This project follows ABNT standards for Brazilian academic theses (TCC - Trabalho de Conclusão de Curso):
- All results can be exported to LaTeX format
- High-resolution figures (300 DPI, PDF format)
- Complete reproducibility documentation
- Comprehensive references in BibTeX format

## 📝 Citation

If you use this code in your research, please cite:

```bibtex
@mastersthesis{yourname2026sentiment,
  title={Interpretability Analysis of Deep Learning Models for Sentiment Classification},
  author={Your Name},
  year={2026},
  school={Your University}
}
```

## 📄 License

MIT License - see [LICENSE](LICENSE) file for details

## 🙏 Acknowledgments

- IMDB dataset providers
- Hugging Face Transformers library
- LIME and SHAP authors
- PyTorch team

## 📧 Contact

- **Author**: Your Name
- **Email**: your.email@example.com
- **Institution**: Your University

---

**Note**: This is a TCC (Final Thesis) project following ABNT standards. All code and experiments are designed for reproducibility and academic rigor.

For detailed development guidelines, see [AGENTS.md](./AGENTS.md).
