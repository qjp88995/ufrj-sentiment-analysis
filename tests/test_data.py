"""Tests for data loading and preprocessing modules."""

import pytest
import pandas as pd
from pathlib import Path
from src.data.loader import (
    load_imdb_data,
    load_train_data,
    load_test_data,
    get_data_statistics,
    DataLoadError
)
from src.data.preprocessing import (
    clean_text,
    remove_html_tags,
    remove_urls,
    split_data
)
from src.data.dataset import (
    ImdbDataset,
    ImdbBertDataset,
    ImdbLSTMDataset,
    build_vocabulary
)


class TestDataLoader:
    """Test data loading functions."""
    
    def test_load_train_data(self):
        """Test loading training data."""
        df = load_train_data('data/raw')
        
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 25000
        assert 'id' in df.columns
        assert 'sentiment' in df.columns
        assert 'review' in df.columns
    
    def test_load_train_data_labels(self):
        """Test that training data has valid labels."""
        df = load_train_data('data/raw')
        
        # Check labels are binary
        assert df['sentiment'].isin([0, 1]).all()
        
        # Check class balance
        class_dist = df['sentiment'].value_counts()
        assert class_dist[0] == 12500
        assert class_dist[1] == 12500
    
    def test_load_test_data(self):
        """Test loading test data."""
        df = load_test_data('data/raw')
        
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 25000
        assert 'id' in df.columns
        assert 'review' in df.columns
    
    def test_load_nonexistent_file(self):
        """Test loading non-existent file raises error."""
        with pytest.raises(DataLoadError):
            load_imdb_data('nonexistent_file.tsv')
    
    def test_get_data_statistics(self):
        """Test data statistics calculation."""
        df = load_train_data('data/raw')
        stats = get_data_statistics(df)
        
        assert stats['num_samples'] == 25000
        assert stats['num_positive'] == 12500
        assert stats['num_negative'] == 12500
        assert 'avg_word_count' in stats
        assert stats['avg_word_count'] > 0


class TestPreprocessing:
    """Test preprocessing functions."""
    
    def test_remove_html_tags(self):
        """Test HTML tag removal."""
        text = "<br />This is <b>great</b>!"
        cleaned = remove_html_tags(text)
        
        assert '<br />' not in cleaned
        assert '<b>' not in cleaned
        assert 'great' in cleaned
    
    def test_remove_urls(self):
        """Test URL removal."""
        text = "Check out http://example.com and www.test.com"
        cleaned = remove_urls(text)
        
        assert 'http://example.com' not in cleaned
        assert 'www.test.com' not in cleaned
        assert 'Check out' in cleaned
    
    def test_clean_text_lowercase(self):
        """Test lowercase conversion."""
        text = "THIS IS UPPERCASE"
        cleaned = clean_text(text, lowercase=True)
        
        assert cleaned == 'this is uppercase'
    
    def test_clean_text_full_pipeline(self):
        """Test full cleaning pipeline."""
        text = "<br />This MOVIE is GREAT! http://imdb.com"
        cleaned = clean_text(
            text,
            lowercase=True,
            remove_html=True,
            remove_url=True
        )
        
        assert '<br />' not in cleaned
        assert 'http://imdb.com' not in cleaned
        assert cleaned == 'this movie is great!'
    
    def test_clean_text_empty_input(self):
        """Test that empty input raises error."""
        with pytest.raises(ValueError):
            clean_text("")
        
        with pytest.raises(ValueError):
            clean_text(None)
    
    def test_split_data(self):
        """Test train/val/test splitting."""
        df = load_train_data('data/raw')
        train, val, test = split_data(
            df,
            train_ratio=0.8,
            val_ratio=0.1,
            test_ratio=0.1,
            random_state=42
        )
        
        # Check sizes
        assert len(train) == 20000
        assert len(val) == 2500
        assert len(test) == 2500
        
        # Check no overlap
        train_ids = set(train['id'])
        val_ids = set(val['id'])
        test_ids = set(test['id'])
        
        assert len(train_ids & val_ids) == 0
        assert len(train_ids & test_ids) == 0
        assert len(val_ids & test_ids) == 0
    
    def test_split_data_stratified(self):
        """Test that stratified split maintains class balance."""
        df = load_train_data('data/raw')
        train, val, test = split_data(df, random_state=42, stratify=True)
        
        # Check train balance
        train_dist = train['sentiment'].value_counts()
        assert train_dist[0] == train_dist[1]
        
        # Check val balance
        val_dist = val['sentiment'].value_counts()
        assert val_dist[0] == val_dist[1]
        
        # Check test balance
        test_dist = test['sentiment'].value_counts()
        assert test_dist[0] == test_dist[1]


class TestDatasets:
    """Test PyTorch Dataset classes."""
    
    def test_imdb_dataset_basic(self):
        """Test basic ImdbDataset functionality."""
        df = pd.DataFrame({
            'review': ['This is great!', 'This is bad.'],
            'sentiment': [1, 0]
        })
        
        dataset = ImdbDataset(df)
        
        assert len(dataset) == 2
        assert dataset.has_labels is True
        
        item = dataset[0]
        assert 'text' in item
        assert 'label' in item
        assert item['label'] in [0, 1]
    
    def test_imdb_bert_dataset(self, reset_random_seeds):
        """Test ImdbBertDataset with tokenizer."""
        from transformers import BertTokenizer
        
        df = pd.DataFrame({
            'review': ['This is a test review.', 'Another test.'],
            'sentiment': [1, 0]
        })
        
        tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        dataset = ImdbBertDataset(df, tokenizer, max_length=32)
        
        assert len(dataset) == 2
        
        item = dataset[0]
        assert 'input_ids' in item
        assert 'attention_mask' in item
        assert 'labels' in item
        
        # Check shapes
        assert item['input_ids'].shape == (32,)
        assert item['attention_mask'].shape == (32,)
        assert item['labels'].shape == ()
    
    def test_build_vocabulary(self):
        """Test vocabulary building."""
        texts = [
            "hello world",
            "hello there",
            "world peace",
            "peace world"
        ]
        
        vocab = build_vocabulary(texts, max_vocab_size=10, min_freq=1)
        
        # Should have special tokens + frequent words
        assert '<PAD>' in vocab
        assert '<UNK>' in vocab
        assert 'hello' in vocab
        assert 'world' in vocab
        
        # Check IDs are unique
        ids = list(vocab.values())
        assert len(ids) == len(set(ids))
    
    def test_imdb_lstm_dataset(self):
        """Test ImdbLSTMDataset."""
        df = pd.DataFrame({
            'review': ['hello world test', 'another test'],
            'sentiment': [1, 0]
        })
        
        vocab = build_vocabulary(df['review'].tolist(), max_vocab_size=100)
        dataset = ImdbLSTMDataset(df, vocab, max_length=10)
        
        assert len(dataset) == 2
        
        item = dataset[0]
        assert 'input_ids' in item
        assert 'length' in item
        assert 'labels' in item
        assert item['input_ids'].shape == (10,)


class TestDataIntegration:
    """Integration tests for complete data pipeline."""
    
    def test_full_pipeline(self, reset_random_seeds):
        """Test complete data loading and preprocessing pipeline."""
        # Load data
        df = load_train_data('data/raw')
        assert len(df) == 25000
        
        # Split data
        train, val, test = split_data(df, random_state=42)
        assert len(train) + len(val) + len(test) == len(df)
        
        # Get statistics
        stats = get_data_statistics(train)
        assert stats['num_samples'] == 20000
        assert stats['num_positive'] + stats['num_negative'] == 20000
        
        # Create dataset (small sample for speed)
        from transformers import BertTokenizer
        tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        small_train = train.head(10)
        dataset = ImdbBertDataset(small_train, tokenizer, max_length=128)
        
        assert len(dataset) == 10
        
        # Verify we can iterate
        for i in range(len(dataset)):
            item = dataset[i]
            assert 'input_ids' in item
            assert 'labels' in item
