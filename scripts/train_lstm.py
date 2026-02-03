#!/usr/bin/env python
"""Train BiLSTM model for IMDB sentiment classification."""

import os
import sys
import json
import time
import random
import re
from pathlib import Path
from typing import Dict, List, Tuple
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve
)

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# ============================================================================
# Configuration
# ============================================================================
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
torch.cuda.manual_seed_all(RANDOM_SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# Model Configuration
VOCAB_SIZE = 20000
EMBED_DIM = 128
HIDDEN_DIM = 256
NUM_LAYERS = 2
BIDIRECTIONAL = True
DROPOUT = 0.5
MAX_LENGTH = 256

# Training Configuration
BATCH_SIZE = 32
LEARNING_RATE = 0.001
NUM_EPOCHS = 10
PATIENCE = 3

# Paths
DATA_DIR = project_root / 'data' / 'processed'
MODEL_DIR = project_root / 'models' / 'checkpoints'
FINAL_MODEL_DIR = project_root / 'models' / 'final'
RESULTS_DIR = project_root / 'results'
METRICS_DIR = RESULTS_DIR / 'metrics'
PLOTS_DIR = RESULTS_DIR / 'plots'

# Create directories
MODEL_DIR.mkdir(parents=True, exist_ok=True)
FINAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# ============================================================================
# Tokenization
# ============================================================================
def simple_tokenize(text: str) -> List[str]:
    """Simple word tokenization."""
    text = text.lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    tokens = text.split()
    return tokens

def text_to_indices(text: str, word2idx: dict, max_length: int = MAX_LENGTH) -> List[int]:
    """Convert text to list of indices."""
    tokens = simple_tokenize(text)
    indices = [word2idx.get(token, word2idx['<UNK>']) for token in tokens]
    
    if len(indices) > max_length:
        indices = indices[:max_length]
    
    return indices

# ============================================================================
# Dataset
# ============================================================================
class IMDBDataset(Dataset):
    """PyTorch Dataset for IMDB reviews."""
    
    def __init__(self, dataframe: pd.DataFrame, word2idx: dict, max_length: int = MAX_LENGTH):
        self.reviews = dataframe['review'].values
        self.labels = dataframe['sentiment'].values
        self.word2idx = word2idx
        self.max_length = max_length
    
    def __len__(self) -> int:
        return len(self.reviews)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        review = self.reviews[idx]
        label = self.labels[idx]
        
        indices = text_to_indices(review, self.word2idx, self.max_length)
        length = len(indices)
        
        return torch.tensor(indices, dtype=torch.long), torch.tensor(label, dtype=torch.long), length

def collate_fn(batch):
    """Custom collate function to pad sequences."""
    sequences, labels, lengths = zip(*batch)
    
    padded_sequences = nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=0)
    labels = torch.stack(labels)
    lengths = torch.tensor(lengths, dtype=torch.long)
    
    return padded_sequences, labels, lengths

# ============================================================================
# Model
# ============================================================================
class BiLSTMClassifier(nn.Module):
    """Bidirectional LSTM for sentiment classification."""
    
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        num_layers: int,
        num_classes: int = 2,
        dropout: float = 0.5,
        bidirectional: bool = True
    ):
        super(BiLSTMClassifier, self).__init__()
        
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        lstm_output_dim = hidden_dim * 2 if bidirectional else hidden_dim
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(lstm_output_dim, num_classes)
    
    def forward(self, x, lengths):
        embedded = self.embedding(x)
        
        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )
        
        packed_output, (hidden, cell) = self.lstm(packed)
        
        output, output_lengths = pad_packed_sequence(packed_output, batch_first=True)
        
        if self.lstm.bidirectional:
            hidden_fwd = hidden[-2, :, :]
            hidden_bwd = hidden[-1, :, :]
            hidden = torch.cat([hidden_fwd, hidden_bwd], dim=1)
        else:
            hidden = hidden[-1, :, :]
        
        hidden = self.dropout(hidden)
        logits = self.fc(hidden)
        
        return logits

# ============================================================================
# Training Functions
# ============================================================================
def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    pbar = tqdm(dataloader, desc='Training')
    for sequences, labels, lengths in pbar:
        sequences = sequences.to(device)
        labels = labels.to(device)
        lengths = lengths.to(device)
        
        optimizer.zero_grad()
        logits = model(sequences, lengths)
        loss = criterion(logits, labels)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    
    return avg_loss, accuracy

def evaluate(model, dataloader, criterion, device):
    """Evaluate model."""
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for sequences, labels, lengths in tqdm(dataloader, desc='Evaluating'):
            sequences = sequences.to(device)
            labels = labels.to(device)
            lengths = lengths.to(device)
            
            logits = model(sequences, lengths)
            loss = criterion(logits, labels)
            
            total_loss += loss.item()
            probs = F.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    
    return avg_loss, accuracy, np.array(all_preds), np.array(all_labels), np.array(all_probs)

# ============================================================================
# Main
# ============================================================================
def main():
    print("="*70)
    print("BiLSTM Training Script")
    print("="*70)
    
    # Load data
    print("\n1. Loading data...")
    train_df = pd.read_csv(DATA_DIR / 'train.csv')
    val_df = pd.read_csv(DATA_DIR / 'val.csv')
    test_df = pd.read_csv(DATA_DIR / 'test.csv')
    print(f"   Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")
    
    # Build vocabulary
    print("\n2. Building vocabulary...")
    word_counts = Counter()
    for review in tqdm(train_df['review'], desc='   Counting words'):
        tokens = simple_tokenize(review)
        word_counts.update(tokens)
    
    most_common = word_counts.most_common(VOCAB_SIZE - 2)
    word2idx = {'<PAD>': 0, '<UNK>': 1}
    for i, (word, count) in enumerate(most_common, start=2):
        word2idx[word] = i
    
    print(f"   Vocabulary size: {len(word2idx):,}")
    
    # Create datasets
    print("\n3. Creating datasets...")
    train_dataset = IMDBDataset(train_df, word2idx)
    val_dataset = IMDBDataset(val_df, word2idx)
    test_dataset = IMDBDataset(test_df, word2idx)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE*2, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE*2, shuffle=False, collate_fn=collate_fn)
    print(f"   Train batches: {len(train_loader)} | Val: {len(val_loader)} | Test: {len(test_loader)}")
    
    # Initialize model
    print("\n4. Initializing model...")
    model = BiLSTMClassifier(
        vocab_size=len(word2idx),
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
        bidirectional=BIDIRECTIONAL
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   Total parameters: {total_params:,}")
    
    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=1)
    
    # Training loop
    print("\n5. Training...")
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_val_loss = float('inf')
    patience_counter = 0
    
    start_time = time.time()
    
    for epoch in range(NUM_EPOCHS):
        epoch_start = time.time()
        
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, _, _, _ = evaluate(model, val_loader, criterion, device)
        
        scheduler.step(val_loss)
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        epoch_time = time.time() - epoch_start
        
        print(f"   Epoch {epoch+1}/{NUM_EPOCHS} ({epoch_time:.1f}s)")
        print(f"     Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"     Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc,
                'word2idx': word2idx,
                'config': {
                    'vocab_size': len(word2idx),
                    'embed_dim': EMBED_DIM,
                    'hidden_dim': HIDDEN_DIM,
                    'num_layers': NUM_LAYERS,
                    'dropout': DROPOUT,
                    'bidirectional': BIDIRECTIONAL
                }
            }
            torch.save(checkpoint, FINAL_MODEL_DIR / 'lstm_best.pt')
            print(f"     ✓ Best model saved")
        else:
            patience_counter += 1
            print(f"     Patience: {patience_counter}/{PATIENCE}")
        
        if patience_counter >= PATIENCE:
            print(f"\n   Early stopping at epoch {epoch+1}")
            break
    
    total_time = time.time() - start_time
    print(f"\n   Training completed in {total_time/60:.2f} minutes")
    
    # Plot training curves
    print("\n6. Plotting training curves...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs_range = range(1, len(history['train_loss']) + 1)
    ax1.plot(epochs_range, history['train_loss'], 'o-', label='Train Loss', linewidth=2)
    ax1.plot(epochs_range, history['val_loss'], 's-', label='Val Loss', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(epochs_range, history['train_acc'], 'o-', label='Train Acc', linewidth=2)
    ax2.plot(epochs_range, history['val_acc'], 's-', label='Val Acc', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Training and Validation Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / 'lstm_training_curves.png', dpi=300, bbox_inches='tight')
    plt.savefig(PLOTS_DIR / 'lstm_training_curves.pdf', dpi=300, bbox_inches='tight')
    print(f"   Saved to {PLOTS_DIR}/lstm_training_curves.png|pdf")
    
    # Test evaluation
    print("\n7. Evaluating on test set...")
    checkpoint = torch.load(FINAL_MODEL_DIR / 'lstm_best.pt', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    start_time = time.time()
    test_loss, test_acc, y_pred, y_true, y_probs = evaluate(model, test_loader, criterion, device)
    inference_time = time.time() - start_time
    
    test_precision = precision_score(y_true, y_pred, average='binary')
    test_recall = recall_score(y_true, y_pred, average='binary')
    test_f1 = f1_score(y_true, y_pred, average='binary')
    test_roc_auc = roc_auc_score(y_true, y_probs[:, 1])
    
    print(f"\n   {'='*60}")
    print(f"   TEST SET RESULTS")
    print(f"   {'='*60}")
    print(f"   Accuracy:  {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"   Precision: {test_precision:.4f}")
    print(f"   Recall:    {test_recall:.4f}")
    print(f"   F1-Score:  {test_f1:.4f}")
    print(f"   ROC-AUC:   {test_roc_auc:.4f}")
    print(f"   {'='*60}")
    
    # Confusion matrix
    print("\n8. Plotting confusion matrix...")
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Negative', 'Positive'],
                yticklabels=['Negative', 'Positive'],
                cbar_kws={'label': 'Count'}, ax=ax)
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    ax.set_title('BiLSTM Confusion Matrix (Test Set)')
    
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / 'lstm_confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.savefig(PLOTS_DIR / 'lstm_confusion_matrix.pdf', dpi=300, bbox_inches='tight')
    print(f"   Saved to {PLOTS_DIR}/lstm_confusion_matrix.png|pdf")
    
    # ROC curve
    print("\n9. Plotting ROC curve...")
    fpr, tpr, thresholds = roc_curve(y_true, y_probs[:, 1])
    
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, linewidth=2, label=f'BiLSTM (AUC = {test_roc_auc:.4f})')
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('BiLSTM ROC Curve (Test Set)')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / 'lstm_roc_curve.png', dpi=300, bbox_inches='tight')
    plt.savefig(PLOTS_DIR / 'lstm_roc_curve.pdf', dpi=300, bbox_inches='tight')
    print(f"   Saved to {PLOTS_DIR}/lstm_roc_curve.png|pdf")
    
    # Save metrics
    print("\n10. Saving metrics...")
    metrics = {
        'model': 'BiLSTM',
        'model_params': {
            'vocab_size': len(word2idx),
            'embed_dim': EMBED_DIM,
            'hidden_dim': HIDDEN_DIM,
            'num_layers': NUM_LAYERS,
            'dropout': DROPOUT,
            'bidirectional': BIDIRECTIONAL,
            'max_length': MAX_LENGTH,
            'total_params': total_params
        },
        'training': {
            'train_samples': len(train_df),
            'val_samples': len(val_df),
            'test_samples': len(test_df),
            'batch_size': BATCH_SIZE,
            'learning_rate': LEARNING_RATE,
            'num_epochs': len(history['train_loss']),
            'best_epoch': int(checkpoint['epoch'] + 1),
            'train_time_seconds': float(total_time),
            'train_time_minutes': float(total_time / 60),
            'history': history
        },
        'val_metrics': {
            'loss': float(checkpoint['val_loss']),
            'accuracy': float(checkpoint['val_acc'])
        },
        'test_metrics': {
            'loss': float(test_loss),
            'accuracy': float(test_acc),
            'precision': float(test_precision),
            'recall': float(test_recall),
            'f1': float(test_f1),
            'roc_auc': float(test_roc_auc),
            'inference_time_seconds': float(inference_time)
        },
        'confusion_matrix': cm.tolist(),
        'per_class_metrics': {
            'negative': {
                'precision': float(precision_score(y_true, y_pred, pos_label=0)),
                'recall': float(recall_score(y_true, y_pred, pos_label=0)),
                'f1': float(f1_score(y_true, y_pred, pos_label=0))
            },
            'positive': {
                'precision': float(test_precision),
                'recall': float(test_recall),
                'f1': float(test_f1)
            }
        },
        'environment': {
            'random_seed': RANDOM_SEED,
            'device': str(device),
            'cuda_available': torch.cuda.is_available(),
            'pytorch_version': torch.__version__,
            'date': '2026-02-02'
        }
    }
    
    with open(METRICS_DIR / 'lstm_test_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"   Saved to {METRICS_DIR}/lstm_test_metrics.json")
    print("\n" + "="*70)
    print("✓ Training completed successfully!")
    print("="*70)

if __name__ == '__main__':
    main()
