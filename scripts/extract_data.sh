#!/bin/bash
# Extract IMDB dataset zip files to data/raw/

set -e  # Exit on error

echo "=========================================="
echo "Extracting IMDB Dataset Files"
echo "=========================================="

DATA_DIR="data"
RAW_DIR="${DATA_DIR}/raw"

# Create directories if they don't exist
mkdir -p "${RAW_DIR}"
mkdir -p "${DATA_DIR}/processed"
mkdir -p "${DATA_DIR}/cache"

# Function to extract zip file
extract_zip() {
    local zip_file=$1
    local zip_name=$(basename "${zip_file}")
    
    if [ -f "${zip_file}" ]; then
        echo "✓ Extracting ${zip_name}..."
        unzip -o "${zip_file}" -d "${RAW_DIR}"
        echo "  Done!"
    else
        echo "✗ File not found: ${zip_file}"
    fi
}

# Extract all zip files
extract_zip "${DATA_DIR}/labeledTrainData.tsv.zip"
extract_zip "${DATA_DIR}/testData.tsv.zip"
extract_zip "${DATA_DIR}/unlabeledTrainData.tsv.zip"

echo ""
echo "=========================================="
echo "Extraction Complete!"
echo "=========================================="
echo ""
echo "Files in ${RAW_DIR}:"
ls -lh "${RAW_DIR}"

echo ""
echo "Next steps:"
echo "1. Run notebooks/01_data_exploration.ipynb"
echo "2. Run notebooks/02_data_preprocessing.ipynb"
