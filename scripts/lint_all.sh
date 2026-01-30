#!/bin/bash
# Run all code quality checks

set -e  # Exit on error

echo "=========================================="
echo "Running Code Quality Checks"
echo "=========================================="

# Ensure we're in the project root
cd "$(dirname "$0")/.."

# Black formatting
echo ""
echo "[1/5] Running black (code formatting)..."
black src/ tests/ scripts/*.py --line-length=100
echo "✓ Black complete"

# isort (import sorting)
echo ""
echo "[2/5] Running isort (import sorting)..."
isort src/ tests/ scripts/*.py --profile black --line-length=100
echo "✓ isort complete"

# flake8 (linting)
echo ""
echo "[3/5] Running flake8 (linting)..."
flake8 src/ tests/ --max-line-length=100 --extend-ignore=E203,W503 || true
echo "✓ flake8 complete"

# pylint (code analysis)
echo ""
echo "[4/5] Running pylint (code analysis)..."
pylint src/ --max-line-length=100 --disable=C0103,C0114,R0913,R0914 || true
echo "✓ pylint complete"

# mypy (type checking)
echo ""
echo "[5/5] Running mypy (type checking)..."
mypy src/ --ignore-missing-imports --allow-untyped-defs || true
echo "✓ mypy complete"

echo ""
echo "=========================================="
echo "Code Quality Checks Complete!"
echo "=========================================="
echo ""
echo "Note: Some warnings are expected if dependencies are not installed."
echo "Install dev dependencies with: pip install -e .[dev]"
