#!/bin/bash
# Evaluate all trained models

set -e  # Exit on error

echo "=========================================="
echo "Evaluating All Models"
echo "=========================================="

# Ensure we're in the project root
cd "$(dirname "$0")/.."

# Create results directory if it doesn't exist
mkdir -p results/metrics

# Evaluate each model
for model in svm random_forest lstm bert roberta distilbert; do
    echo ""
    echo "Evaluating ${model}..."
    
    if [ -f "models/final/${model}.pt" ] || [ -f "models/final/${model}_best.pt" ]; then
        python -m src.evaluation.metrics \
            --model "models/final/${model}.pt" \
            --test-data "data/processed/test.csv" \
            --output "results/metrics/${model}_metrics.json"
        echo "✓ ${model} evaluation complete"
    else
        echo "✗ Model not found: models/final/${model}.pt"
    fi
done

echo ""
echo "=========================================="
echo "Generating Comparison Table"
echo "=========================================="

python -m src.evaluation.visualization \
    --metrics-dir "results/metrics" \
    --output "results/metrics/model_comparison.csv"

echo ""
echo "=========================================="
echo "Evaluation Complete!"
echo "=========================================="
echo ""
echo "Results saved to: results/metrics/"
echo ""
echo "View results:"
echo "  cat results/metrics/model_comparison.csv"
echo "  python -c \"import pandas as pd; print(pd.read_csv('results/metrics/model_comparison.csv'))\""
