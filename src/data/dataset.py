"""PyTorch Dataset classes for IMDB sentiment analysis.

This module provides custom Dataset classes for loading and preprocessing
IMDB reviews for different model types (traditional ML, LSTM, BERT, etc.).

Example:
    >>> from transformers import BertTokenizer
    >>> from src.data.dataset import ImdbBertDataset
    >>> tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    >>> dataset = ImdbBertDataset(df, tokenizer, max_length=512)
"""

from typing import Dict, Optional, Any, List
import torch
from torch.utils.data import Dataset
import pandas as pd
import logging


logger = logging.getLogger(__name__)


class ImdbDataset(Dataset):
    """
    Base PyTorch Dataset for IMDB reviews.
    
    This is a simple dataset that returns raw text and labels.
    Use this for traditional ML models or as a base class.
    
    Args:
        data: DataFrame with 'review' and optionally 'sentiment' columns
        transform: Optional text transformation function
        
    Example:
        >>> dataset = ImdbDataset(train_df)
        >>> text, label = dataset[0]
        >>> print(f"Label: {label}, Text length: {len(text)}")
    """
    
    def __init__(
        self,
        data: pd.DataFrame,
        transform: Optional[callable] = None
    ) -> None:
        """Initialize IMDB dataset."""
        if 'review' not in data.columns:
            raise ValueError("DataFrame must contain 'review' column")
        
        self.data = data.reset_index(drop=True)
        self.transform = transform
        self.has_labels = 'sentiment' in data.columns
        
        logger.info(
            f"Created ImdbDataset: {len(self)} samples, "
            f"labeled={self.has_labels}"
        )
    
    def __len__(self) -> int:
        """Return dataset size."""
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Get single item from dataset.
        
        Args:
            idx: Index of item
            
        Returns:
            Dictionary with 'text' and optionally 'label'
        """
        row = self.data.iloc[idx]
        text = row['review']
        
        # Apply transform if provided
        if self.transform:
            text = self.transform(text)
        
        item = {'text': text}
        
        if self.has_labels:
            item['label'] = int(row['sentiment'])
        
        return item


class ImdbBertDataset(Dataset):
    """
    PyTorch Dataset for IMDB reviews with BERT tokenization.
    
    This dataset tokenizes reviews using a Hugging Face tokenizer
    and returns input_ids, attention_mask, and labels ready for BERT.
    
    Args:
        data: DataFrame with 'review' and 'sentiment' columns
        tokenizer: Hugging Face tokenizer (BertTokenizer, RoBERTa, etc.)
        max_length: Maximum sequence length (default: 512)
        truncation: Whether to truncate long sequences (default: True)
        padding: Padding strategy - 'max_length' or 'do_not_pad' (default: 'max_length')
        
    Example:
        >>> from transformers import BertTokenizer
        >>> tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        >>> dataset = ImdbBertDataset(train_df, tokenizer, max_length=512)
        >>> batch = dataset[0]
        >>> print(batch['input_ids'].shape)
        torch.Size([512])
    """
    
    def __init__(
        self,
        data: pd.DataFrame,
        tokenizer: Any,
        max_length: int = 512,
        truncation: bool = True,
        padding: str = 'max_length'
    ) -> None:
        """Initialize BERT dataset."""
        if 'review' not in data.columns:
            raise ValueError("DataFrame must contain 'review' column")
        
        self.data = data.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.truncation = truncation
        self.padding = padding
        self.has_labels = 'sentiment' in data.columns
        
        logger.info(
            f"Created ImdbBertDataset: {len(self)} samples, "
            f"max_length={max_length}, has_labels={self.has_labels}"
        )
    
    def __len__(self) -> int:
        """Return dataset size."""
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get single tokenized item from dataset.
        
        Args:
            idx: Index of item
            
        Returns:
            Dictionary with:
                - 'input_ids': Token IDs (torch.Tensor)
                - 'attention_mask': Attention mask (torch.Tensor)
                - 'labels': Sentiment label (torch.Tensor, if available)
        """
        row = self.data.iloc[idx]
        text = row['review']
        
        # Tokenize
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding=self.padding,
            truncation=self.truncation,
            return_tensors='pt'
        )
        
        # Prepare output
        item = {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0)
        }
        
        # Add token_type_ids if present (BERT has them, RoBERTa doesn't)
        if 'token_type_ids' in encoding:
            item['token_type_ids'] = encoding['token_type_ids'].squeeze(0)
        
        # Add label if available
        if self.has_labels:
            item['labels'] = torch.tensor(row['sentiment'], dtype=torch.long)
        
        return item


class ImdbLSTMDataset(Dataset):
    """
    PyTorch Dataset for IMDB reviews with vocabulary-based tokenization for LSTM.
    
    This dataset converts reviews to sequences of integer IDs based on a vocabulary.
    Suitable for LSTM, GRU, and other RNN models.
    
    Args:
        data: DataFrame with 'review' and 'sentiment' columns
        vocab: Dictionary mapping words to integer IDs
        max_length: Maximum sequence length (default: 500)
        unk_token: Token ID for unknown words (default: 0)
        pad_token: Token ID for padding (default: 0)
        
    Example:
        >>> vocab = {'the': 1, 'movie': 2, 'is': 3, 'great': 4}
        >>> dataset = ImdbLSTMDataset(train_df, vocab, max_length=500)
        >>> batch = dataset[0]
        >>> print(batch['input_ids'].shape)
        torch.Size([500])
    """
    
    def __init__(
        self,
        data: pd.DataFrame,
        vocab: Dict[str, int],
        max_length: int = 500,
        unk_token: int = 0,
        pad_token: int = 0
    ) -> None:
        """Initialize LSTM dataset."""
        if 'review' not in data.columns:
            raise ValueError("DataFrame must contain 'review' column")
        
        self.data = data.reset_index(drop=True)
        self.vocab = vocab
        self.max_length = max_length
        self.unk_token = unk_token
        self.pad_token = pad_token
        self.has_labels = 'sentiment' in data.columns
        
        logger.info(
            f"Created ImdbLSTMDataset: {len(self)} samples, "
            f"vocab_size={len(vocab)}, max_length={max_length}"
        )
    
    def __len__(self) -> int:
        """Return dataset size."""
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get single tokenized item from dataset.
        
        Args:
            idx: Index of item
            
        Returns:
            Dictionary with:
                - 'input_ids': Token IDs (torch.Tensor)
                - 'length': Actual sequence length before padding (torch.Tensor)
                - 'labels': Sentiment label (torch.Tensor, if available)
        """
        row = self.data.iloc[idx]
        text = row['review'].lower()
        
        # Tokenize by splitting on whitespace
        words = text.split()
        
        # Convert to IDs
        token_ids = [
            self.vocab.get(word, self.unk_token) 
            for word in words
        ]
        
        # Get actual length before padding
        actual_length = min(len(token_ids), self.max_length)
        
        # Truncate if too long
        if len(token_ids) > self.max_length:
            token_ids = token_ids[:self.max_length]
        
        # Pad if too short
        if len(token_ids) < self.max_length:
            token_ids = token_ids + [self.pad_token] * (self.max_length - len(token_ids))
        
        # Convert to tensor
        item = {
            'input_ids': torch.tensor(token_ids, dtype=torch.long),
            'length': torch.tensor(actual_length, dtype=torch.long)
        }
        
        # Add label if available
        if self.has_labels:
            item['labels'] = torch.tensor(row['sentiment'], dtype=torch.long)
        
        return item


def build_vocabulary(
    texts: List[str],
    max_vocab_size: Optional[int] = 10000,
    min_freq: int = 2,
    special_tokens: Optional[List[str]] = None
) -> Dict[str, int]:
    """
    Build vocabulary from texts for LSTM/RNN models.
    
    Args:
        texts: List of text samples
        max_vocab_size: Maximum vocabulary size (default: 10000)
        min_freq: Minimum frequency for a word to be included (default: 2)
        special_tokens: List of special tokens to add (default: ['<PAD>', '<UNK>'])
        
    Returns:
        Dictionary mapping words to integer IDs
        
    Example:
        >>> texts = ["hello world", "hello there"]
        >>> vocab = build_vocabulary(texts, max_vocab_size=100)
        >>> print(vocab['hello'])
        2
    """
    from collections import Counter
    
    if special_tokens is None:
        special_tokens = ['<PAD>', '<UNK>']
    
    # Count word frequencies
    word_counts = Counter()
    for text in texts:
        words = text.lower().split()
        word_counts.update(words)
    
    # Filter by minimum frequency
    word_counts = {
        word: count for word, count in word_counts.items()
        if count >= min_freq
    }
    
    # Sort by frequency
    sorted_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)
    
    # Limit vocabulary size
    if max_vocab_size:
        sorted_words = sorted_words[:max_vocab_size - len(special_tokens)]
    
    # Build vocabulary with special tokens first
    vocab = {token: idx for idx, token in enumerate(special_tokens)}
    
    # Add regular words
    for word, _ in sorted_words:
        if word not in vocab:
            vocab[word] = len(vocab)
    
    logger.info(
        f"Built vocabulary: {len(vocab)} words "
        f"(from {len(word_counts)} candidates, {len(texts)} texts)"
    )
    
    return vocab


# Type annotation for tokenizer
from typing import Any
