"""Data loading utilities for IMDB sentiment analysis dataset.

This module provides functions to load and parse IMDB movie review datasets
from TSV files. Supports both labeled and unlabeled data.

Example:
    >>> from src.data.loader import load_imdb_data
    >>> train_df = load_imdb_data('data/raw/labeledTrainData.tsv')
    >>> print(f"Loaded {len(train_df)} reviews")
"""

from pathlib import Path
from typing import Optional, Union, Dict, Any
import pandas as pd
import logging


# Setup logger
logger = logging.getLogger(__name__)


class DataLoadError(Exception):
    """Raised when data loading fails."""
    pass


def load_imdb_data(
    file_path: Union[str, Path],
    encoding: str = 'utf-8',
    validate: bool = True
) -> pd.DataFrame:
    """
    Load IMDB dataset from TSV file.
    
    Args:
        file_path: Path to TSV file (labeledTrainData.tsv or testData.tsv)
        encoding: File encoding (default: 'utf-8')
        validate: Whether to validate data integrity (default: True)
        
    Returns:
        DataFrame with columns: ['id', 'sentiment', 'review'] for labeled data
        or ['id', 'review'] for test data
        
    Raises:
        DataLoadError: If file doesn't exist or cannot be loaded
        ValueError: If data validation fails
        
    Example:
        >>> train_df = load_imdb_data('data/raw/labeledTrainData.tsv')
        >>> print(train_df.shape)
        (25000, 3)
        >>> print(train_df.columns.tolist())
        ['id', 'sentiment', 'review']
    """
    file_path = Path(file_path)
    
    # Check file exists
    if not file_path.exists():
        raise DataLoadError(f"File not found: {file_path}")
    
    logger.info(f"Loading IMDB data from {file_path}")
    
    try:
        # Read TSV file
        df = pd.read_csv(
            file_path,
            sep='\t',
            encoding=encoding,
            quoting=3,  # QUOTE_NONE - don't interpret quotes
            on_bad_lines='warn'
        )
        
        logger.info(f"Loaded {len(df)} samples from {file_path.name}")
        
        # Validate data if requested
        if validate:
            _validate_dataframe(df, file_path.name)
        
        return df
        
    except pd.errors.ParserError as e:
        raise DataLoadError(f"Failed to parse TSV file: {e}") from e
    except Exception as e:
        raise DataLoadError(f"Unexpected error loading data: {e}") from e


def load_train_data(data_dir: Union[str, Path] = 'data/raw') -> pd.DataFrame:
    """
    Load labeled training data.
    
    Args:
        data_dir: Directory containing data files (default: 'data/raw')
        
    Returns:
        DataFrame with 25,000 labeled training samples
        
    Example:
        >>> train_df = load_train_data()
        >>> print(train_df['sentiment'].value_counts())
        1    12500
        0    12500
    """
    data_dir = Path(data_dir)
    train_file = data_dir / 'labeledTrainData.tsv'
    return load_imdb_data(train_file)


def load_test_data(data_dir: Union[str, Path] = 'data/raw') -> pd.DataFrame:
    """
    Load test data (without labels).
    
    Args:
        data_dir: Directory containing data files (default: 'data/raw')
        
    Returns:
        DataFrame with 25,000 test samples (no sentiment labels)
        
    Example:
        >>> test_df = load_test_data()
        >>> print('sentiment' in test_df.columns)
        False
    """
    data_dir = Path(data_dir)
    test_file = data_dir / 'testData.tsv'
    return load_imdb_data(test_file)


def load_unlabeled_data(data_dir: Union[str, Path] = 'data/raw') -> pd.DataFrame:
    """
    Load unlabeled data (for semi-supervised learning).
    
    Args:
        data_dir: Directory containing data files (default: 'data/raw')
        
    Returns:
        DataFrame with 50,000 unlabeled samples
        
    Example:
        >>> unlabeled_df = load_unlabeled_data()
        >>> print(len(unlabeled_df))
        50000
    """
    data_dir = Path(data_dir)
    unlabeled_file = data_dir / 'unlabeledTrainData.tsv'
    return load_imdb_data(unlabeled_file, validate=False)  # No sentiment column


def get_data_statistics(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Calculate comprehensive statistics for IMDB dataset.
    
    Args:
        df: DataFrame containing IMDB reviews
        
    Returns:
        Dictionary containing:
            - 'num_samples': Total number of samples
            - 'num_positive': Number of positive reviews (if labeled)
            - 'num_negative': Number of negative reviews (if labeled)
            - 'avg_length': Average review length in characters
            - 'avg_word_count': Average word count
            - 'min_length': Minimum review length
            - 'max_length': Maximum review length
            - 'has_missing': Whether there are missing values
            - 'num_duplicates': Number of duplicate reviews
            
    Example:
        >>> train_df = load_train_data()
        >>> stats = get_data_statistics(train_df)
        >>> print(f"Average words: {stats['avg_word_count']:.0f}")
    """
    stats = {
        'num_samples': int(len(df)),
        'has_missing': bool(df.isnull().any().any()),
        'num_duplicates': int(df.duplicated(subset=['review']).sum())
    }
    
    # Calculate text statistics
    if 'review' in df.columns:
        df['_char_length'] = df['review'].str.len()
        df['_word_count'] = df['review'].str.split().str.len()
        
        stats['avg_length'] = float(df['_char_length'].mean())
        stats['avg_word_count'] = float(df['_word_count'].mean())
        stats['min_length'] = int(df['_char_length'].min())
        stats['max_length'] = int(df['_char_length'].max())
        stats['median_word_count'] = float(df['_word_count'].median())
        stats['95th_percentile_words'] = float(df['_word_count'].quantile(0.95))
        
        # Clean up temporary columns
        df.drop(['_char_length', '_word_count'], axis=1, inplace=True)
    
    # Class distribution (if labeled)
    if 'sentiment' in df.columns:
        class_dist = df['sentiment'].value_counts()
        stats['num_positive'] = int(class_dist.get(1, 0))
        stats['num_negative'] = int(class_dist.get(0, 0))
        stats['class_balance'] = float(stats['num_positive'] / stats['num_negative']) \
            if stats['num_negative'] > 0 else 0.0
    
    return stats


def _validate_dataframe(df: pd.DataFrame, filename: str) -> None:
    """
    Validate DataFrame structure and content.
    
    Args:
        df: DataFrame to validate
        filename: Name of source file (for error messages)
        
    Raises:
        ValueError: If validation fails
    """
    # Check if DataFrame is empty
    if len(df) == 0:
        raise ValueError(f"Loaded DataFrame from {filename} is empty")
    
    # Check required columns
    required_cols = ['id', 'review']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column '{col}' in {filename}")
    
    # Check for labeled data (training set)
    if 'sentiment' in df.columns:
        # Validate sentiment values
        valid_sentiments = df['sentiment'].isin([0, 1])
        if not valid_sentiments.all():
            invalid_count = (~valid_sentiments).sum()
            raise ValueError(
                f"Found {invalid_count} invalid sentiment values in {filename}. "
                "Expected 0 or 1."
            )
        
        # Check class balance (warn if imbalanced)
        class_dist = df['sentiment'].value_counts()
        balance_ratio = class_dist.min() / class_dist.max()
        if balance_ratio < 0.8:
            logger.warning(
                f"Class imbalance detected in {filename}: "
                f"ratio={balance_ratio:.2f}"
            )
    
    # Check for missing values
    missing_count = df.isnull().sum().sum()
    if missing_count > 0:
        logger.warning(f"Found {missing_count} missing values in {filename}")
    
    # Check for empty reviews
    if 'review' in df.columns:
        empty_reviews = (df['review'].str.strip() == '').sum()
        if empty_reviews > 0:
            logger.warning(f"Found {empty_reviews} empty reviews in {filename}")
    
    logger.info(f"Data validation passed for {filename}")


def preview_sample(df: pd.DataFrame, n: int = 3, show_full: bool = False) -> None:
    """
    Display sample reviews from dataset.
    
    Args:
        df: DataFrame containing reviews
        n: Number of samples to display (default: 3)
        show_full: Whether to show full review text (default: False)
        
    Example:
        >>> train_df = load_train_data()
        >>> preview_sample(train_df, n=2)
    """
    print(f"\n{'='*70}")
    print(f"Dataset Preview ({n} samples)")
    print('='*70)
    
    for idx in range(min(n, len(df))):
        row = df.iloc[idx]
        print(f"\nSample {idx + 1}:")
        print(f"  ID: {row['id']}")
        
        if 'sentiment' in df.columns:
            sentiment_label = 'Positive' if row['sentiment'] == 1 else 'Negative'
            print(f"  Sentiment: {sentiment_label} ({row['sentiment']})")
        
        review_text = row['review']
        if not show_full and len(review_text) > 200:
            review_text = review_text[:200] + '...'
        
        print(f"  Review: {review_text}")
    
    print('='*70)


# Convenience function for loading all datasets at once
def load_all_data(
    data_dir: Union[str, Path] = 'data/raw'
) -> Dict[str, pd.DataFrame]:
    """
    Load all IMDB datasets (train, test, unlabeled).
    
    Args:
        data_dir: Directory containing data files (default: 'data/raw')
        
    Returns:
        Dictionary with keys: 'train', 'test', 'unlabeled'
        
    Example:
        >>> datasets = load_all_data()
        >>> print(f"Train: {len(datasets['train'])}")
        >>> print(f"Test: {len(datasets['test'])}")
        >>> print(f"Unlabeled: {len(datasets['unlabeled'])}")
    """
    logger.info("Loading all IMDB datasets...")
    
    datasets = {
        'train': load_train_data(data_dir),
        'test': load_test_data(data_dir),
        'unlabeled': load_unlabeled_data(data_dir)
    }
    
    logger.info(
        f"Loaded {len(datasets['train'])} train, "
        f"{len(datasets['test'])} test, "
        f"{len(datasets['unlabeled'])} unlabeled samples"
    )
    
    return datasets
