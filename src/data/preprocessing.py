"""Text preprocessing utilities for IMDB sentiment analysis.

This module provides functions for cleaning and preprocessing IMDB movie reviews,
including HTML removal, text normalization, and train/val/test splitting.

Example:
    >>> from src.data.preprocessing import clean_text, split_data
    >>> clean_review = clean_text("<br />This movie is great!")
    >>> print(clean_review)
    'this movie is great'
"""

import re
from pathlib import Path
from typing import Tuple, Optional, List
import pandas as pd
from sklearn.model_selection import train_test_split
import logging


# Setup logger
logger = logging.getLogger(__name__)


def remove_html_tags(text: str) -> str:
    """
    Remove HTML tags from text.
    
    Args:
        text: Input text containing HTML tags
        
    Returns:
        Text with HTML tags removed
        
    Example:
        >>> remove_html_tags("This is <br />great!")
        'This is great!'
        >>> remove_html_tags("<a href='#'>Link</a> text")
        'Link text'
    """
    # Remove HTML tags
    clean = re.sub(r'<[^>]+>', ' ', text)
    # Remove extra whitespace
    clean = re.sub(r'\s+', ' ', clean)
    return clean.strip()


def remove_urls(text: str) -> str:
    """
    Remove URLs from text.
    
    Args:
        text: Input text containing URLs
        
    Returns:
        Text with URLs removed
        
    Example:
        >>> remove_urls("Check out http://example.com for more!")
        'Check out for more!'
    """
    # Remove URLs
    clean = re.sub(r'http\S+|www\.\S+', '', text)
    return clean.strip()


def remove_special_chars(
    text: str,
    keep_punctuation: bool = True
) -> str:
    """
    Remove special characters from text.
    
    Args:
        text: Input text
        keep_punctuation: Whether to keep basic punctuation (.,!?) (default: True)
        
    Returns:
        Text with special characters removed
        
    Example:
        >>> remove_special_chars("Hello!!! @#$% World...")
        'Hello!!! World...'
        >>> remove_special_chars("Hello!!! @#$% World...", keep_punctuation=False)
        'Hello World'
    """
    if keep_punctuation:
        # Keep letters, numbers, spaces, and basic punctuation
        clean = re.sub(r'[^a-zA-Z0-9\s.,!?\'-]', '', text)
    else:
        # Keep only letters, numbers, and spaces
        clean = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    
    # Remove extra whitespace
    clean = re.sub(r'\s+', ' ', clean)
    return clean.strip()


def normalize_whitespace(text: str) -> str:
    """
    Normalize whitespace in text.
    
    Args:
        text: Input text
        
    Returns:
        Text with normalized whitespace
        
    Example:
        >>> normalize_whitespace("Too    many   spaces")
        'Too many spaces'
    """
    # Replace multiple spaces with single space
    clean = re.sub(r'\s+', ' ', text)
    return clean.strip()


def clean_text(
    text: str,
    lowercase: bool = True,
    remove_html: bool = True,
    remove_url: bool = True,
    remove_special: bool = False,
    keep_punctuation: bool = True
) -> str:
    """
    Comprehensive text cleaning pipeline.
    
    Args:
        text: Input text to clean
        lowercase: Convert to lowercase (default: True)
        remove_html: Remove HTML tags (default: True)
        remove_url: Remove URLs (default: True)
        remove_special: Remove special characters (default: False)
        keep_punctuation: Keep basic punctuation if removing special chars (default: True)
        
    Returns:
        Cleaned text
        
    Raises:
        ValueError: If text is None or empty
        
    Example:
        >>> text = "<br />This movie is EXCELLENT! http://imdb.com"
        >>> clean_text(text)
        'this movie is excellent!'
        
    Note:
        For BERT/RoBERTa, minimal preprocessing is recommended.
        The tokenizer handles most normalization.
    """
    if not text or not isinstance(text, str):
        raise ValueError("Input text must be a non-empty string")
    
    # HTML removal
    if remove_html:
        text = remove_html_tags(text)
    
    # URL removal
    if remove_url:
        text = remove_urls(text)
    
    # Special character removal
    if remove_special:
        text = remove_special_chars(text, keep_punctuation=keep_punctuation)
    
    # Normalize whitespace
    text = normalize_whitespace(text)
    
    # Lowercase
    if lowercase:
        text = text.lower()
    
    return text


def batch_clean_text(
    texts: List[str],
    **kwargs
) -> List[str]:
    """
    Clean multiple texts using the same parameters.
    
    Args:
        texts: List of texts to clean
        **kwargs: Arguments to pass to clean_text()
        
    Returns:
        List of cleaned texts
        
    Example:
        >>> texts = ["<br />Great!", "Terrible movie"]
        >>> cleaned = batch_clean_text(texts, lowercase=True)
        >>> print(cleaned)
        ['great!', 'terrible movie']
    """
    return [clean_text(text, **kwargs) for text in texts]


def split_data(
    df: pd.DataFrame,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    random_state: int = 42,
    stratify: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split dataset into train, validation, and test sets.
    
    Args:
        df: DataFrame to split (must contain 'sentiment' column for stratification)
        train_ratio: Proportion for training set (default: 0.8)
        val_ratio: Proportion for validation set (default: 0.1)
        test_ratio: Proportion for test set (default: 0.1)
        random_state: Random seed for reproducibility (default: 42)
        stratify: Whether to stratify by sentiment (default: True)
        
    Returns:
        Tuple of (train_df, val_df, test_df)
        
    Raises:
        ValueError: If ratios don't sum to 1.0 or data is insufficient
        
    Example:
        >>> from src.data.loader import load_train_data
        >>> train_df = load_train_data()
        >>> train, val, test = split_data(train_df, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1)
        >>> print(f"Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
        Train: 20000, Val: 2500, Test: 2500
    """
    # Validate ratios
    total_ratio = train_ratio + val_ratio + test_ratio
    if not (0.99 <= total_ratio <= 1.01):  # Allow small floating point errors
        raise ValueError(
            f"Ratios must sum to 1.0. Got {train_ratio} + {val_ratio} + {test_ratio} = {total_ratio}"
        )
    
    # Check minimum samples
    min_samples = 100
    if len(df) < min_samples:
        raise ValueError(f"Dataset too small: {len(df)} samples (minimum: {min_samples})")
    
    # Determine stratification column
    stratify_col = None
    if stratify and 'sentiment' in df.columns:
        stratify_col = df['sentiment']
        logger.info("Using stratified split based on sentiment")
    else:
        logger.info("Using random split (no stratification)")
    
    # First split: separate test set
    train_val_df, test_df = train_test_split(
        df,
        test_size=test_ratio,
        random_state=random_state,
        stratify=stratify_col
    )
    
    # Second split: separate validation from training
    # Adjust val_ratio relative to remaining data
    adjusted_val_ratio = val_ratio / (train_ratio + val_ratio)
    
    stratify_col_train_val = None
    if stratify and 'sentiment' in train_val_df.columns:
        stratify_col_train_val = train_val_df['sentiment']
    
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=adjusted_val_ratio,
        random_state=random_state,
        stratify=stratify_col_train_val
    )
    
    # Log split statistics
    logger.info(
        f"Data split complete: "
        f"Train={len(train_df)} ({len(train_df)/len(df)*100:.1f}%), "
        f"Val={len(val_df)} ({len(val_df)/len(df)*100:.1f}%), "
        f"Test={len(test_df)} ({len(test_df)/len(df)*100:.1f}%)"
    )
    
    # Verify class balance (if applicable)
    if 'sentiment' in df.columns:
        for name, split_df in [('Train', train_df), ('Val', val_df), ('Test', test_df)]:
            class_dist = split_df['sentiment'].value_counts()
            logger.info(
                f"{name} distribution: "
                f"Neg={class_dist.get(0, 0)}, Pos={class_dist.get(1, 0)}"
            )
    
    return train_df, val_df, test_df


def save_processed_data(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: Union[str, Path] = 'data/processed',
    file_format: str = 'csv'
) -> None:
    """
    Save processed datasets to disk.
    
    Args:
        train_df: Training DataFrame
        val_df: Validation DataFrame
        test_df: Test DataFrame
        output_dir: Directory to save processed data (default: 'data/processed')
        file_format: Output format - 'csv' or 'parquet' (default: 'csv')
        
    Raises:
        ValueError: If file_format is not supported
        
    Example:
        >>> train, val, test = split_data(df)
        >>> save_processed_data(train, val, test)
        # Saves to data/processed/train.csv, val.csv, test.csv
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if file_format not in ['csv', 'parquet']:
        raise ValueError(f"Unsupported format: {file_format}. Use 'csv' or 'parquet'")
    
    logger.info(f"Saving processed data to {output_dir} as {file_format}")
    
    # Save each split
    for name, df in [('train', train_df), ('val', val_df), ('test', test_df)]:
        output_file = output_dir / f"{name}.{file_format}"
        
        if file_format == 'csv':
            df.to_csv(output_file, index=False)
        else:  # parquet
            df.to_parquet(output_file, index=False)
        
        logger.info(f"Saved {name}: {len(df)} samples to {output_file}")
    
    logger.info("All processed data saved successfully")


def get_vocab_stats(texts: List[str], top_n: int = 20) -> Dict[str, Any]:
    """
    Get vocabulary statistics from texts.
    
    Args:
        texts: List of text samples
        top_n: Number of top words to return (default: 20)
        
    Returns:
        Dictionary containing:
            - 'vocab_size': Total unique words
            - 'total_words': Total word count
            - 'top_words': List of (word, count) tuples
            - 'avg_words_per_doc': Average words per document
            
    Example:
        >>> texts = ["hello world", "hello there", "world peace"]
        >>> stats = get_vocab_stats(texts, top_n=3)
        >>> print(stats['vocab_size'])
        5
    """
    from collections import Counter
    
    # Tokenize and count
    all_words = []
    for text in texts:
        words = text.lower().split()
        all_words.extend(words)
    
    word_counts = Counter(all_words)
    
    stats = {
        'vocab_size': len(word_counts),
        'total_words': len(all_words),
        'top_words': word_counts.most_common(top_n),
        'avg_words_per_doc': len(all_words) / len(texts) if texts else 0
    }
    
    return stats


# Import Path type
from pathlib import Path
from typing import Union
