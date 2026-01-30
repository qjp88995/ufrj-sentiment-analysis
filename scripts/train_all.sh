#!/bin/bash
# Train all models sequentially

set -e  # Exit on error

echo "=========================================="
echo "Training All Models"
echo "=========================================="

# Ensure we're in the project root
cd "$(dirname "$0")/.."

# Traditional ML models (fast)
echo ""
echo "[1/6] Training SVM..."
python -m src.training.trainer --model svm --data data/processed/train.csv

echo ""
echo "[2/6] Training Random Forest..."
python -m src.training.trainer --model random_forest --data data/processed/train.csv

# LSTM models (medium speed)
echo ""
echo "[3/6] Training LSTM..."
python -m src.training.trainer --model lstm --epochs 10 --batch-size 32 --lr 0.001

# Transformer models (slow, GPU recommended)
echo ""
echo "[4/6] Training BERT..."
python -m src.training.trainer --model bert --epochs 3 --batch-size 16 --lr 2e-5 --max-length 512

echo ""
echo "[5/6] Training RoBERTa..."
python -m src.training.trainer --model roberta --epochs 3 --batch-size 16 --lr 2e-5 --max-length 512

echo ""
echo "[6/6] Training DistilBERT..."
python -m src.training.trainer --model distilbert --epochs 3 --batch-size 16 --lr 2e-5 --max-length 512

echo ""
echo "=========================================="
echo "All Models Trained!"
echo "=========================================="
echo ""
echo "Trained models saved to: models/final/"
echo ""
echo "Next steps:"
echo "1. Run bash scripts/evaluate_all.sh"
echo "2. Open notebooks/09_model_comparison.ipynb"
echo "3. Run interpretability analysis notebooks (10-12)"
