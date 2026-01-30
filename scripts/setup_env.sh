#!/bin/bash
# Setup development environment for sentiment-analysis project

set -e  # Exit on error

echo "=========================================="
echo "Setting up Sentiment Analysis Environment"
echo "=========================================="

# Check if conda is available
if ! command -v conda &> /dev/null; then
    echo "✗ Error: conda not found. Please install Miniconda or Anaconda."
    exit 1
fi

echo "✓ Conda found: $(conda --version)"

# Create conda environment
echo ""
echo "Creating conda environment from environment.yml..."
conda env create -f environment.yml -y

echo ""
echo "Activating environment..."
eval "$(conda shell.bash hook)"
conda activate sentiment-analysis

# Install package in editable mode
echo ""
echo "Installing package in editable mode..."
pip install -e .

# Setup pre-commit hooks (optional)
if command -v nbstripout &> /dev/null; then
    echo ""
    echo "Setting up nbstripout for notebooks..."
    nbstripout --install
fi

# Verify installation
echo ""
echo "=========================================="
echo "Verifying Installation"
echo "=========================================="

python -c "import torch; print(f'✓ PyTorch: {torch.__version__}')"
python -c "import transformers; print(f'✓ Transformers: {transformers.__version__}')"
python -c "import torch; print(f'✓ CUDA available: {torch.cuda.is_available()}')"

if python -c "import torch; exit(0 if torch.cuda.is_available() else 1)"; then
    python -c "import torch; print(f'✓ GPU: {torch.cuda.get_device_name(0)}')"
    python -c "import torch; print(f'✓ CUDA version: {torch.version.cuda}')"
fi

echo ""
echo "=========================================="
echo "Setup Complete!"
echo "=========================================="
echo ""
echo "To activate the environment, run:"
echo "  conda activate sentiment-analysis"
echo ""
echo "To extract data, run:"
echo "  bash scripts/extract_data.sh"
echo ""
echo "To start Jupyter Lab, run:"
echo "  jupyter lab --port=8888"
