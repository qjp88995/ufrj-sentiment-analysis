"""Evaluation metrics for sentiment classification models.

This module provides functions to calculate and visualize various performance
metrics for binary sentiment classification.

Example:
    >>> from src.evaluation.metrics import calculate_metrics, plot_confusion_matrix
    >>> metrics = calculate_metrics(y_true, y_pred, y_proba)
    >>> print(f"Accuracy: {metrics['accuracy']:.4f}")
"""

from typing import Dict, Optional, List, Any, Union
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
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
from pathlib import Path
import logging


logger = logging.getLogger(__name__)


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None
) -> Dict[str, Union[float, Dict[str, Any]]]:
    """
    Calculate comprehensive evaluation metrics.
    
    Args:
        y_true: True labels (shape: [n_samples])
        y_pred: Predicted labels (shape: [n_samples])
        y_proba: Prediction probabilities (shape: [n_samples, 2], optional)
        
    Returns:
        Dictionary containing:
            - 'accuracy': Overall accuracy
            - 'precision': Precision score
            - 'recall': Recall score
            - 'f1': F1 score
            - 'roc_auc': ROC-AUC score (if y_proba provided)
            - 'confusion_matrix': Confusion matrix as list
            - 'classification_report': Per-class metrics
            
    Example:
        >>> metrics = calculate_metrics(y_true, y_pred, y_proba)
        >>> print(f"F1 Score: {metrics['f1']:.4f}")
    """
    metrics = {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'precision': float(precision_score(y_true, y_pred, average='binary', zero_division=0)),
        'recall': float(recall_score(y_true, y_pred, average='binary', zero_division=0)),
        'f1': float(f1_score(y_true, y_pred, average='binary', zero_division=0))
    }
    
    # Add ROC-AUC if probabilities provided
    if y_proba is not None:
        # Handle different probability formats
        if y_proba.ndim == 2 and y_proba.shape[1] == 2:
            # Binary classification with 2 columns
            proba_positive = y_proba[:, 1]
        elif y_proba.ndim == 1:
            # Already the positive class probability
            proba_positive = y_proba
        else:
            proba_positive = y_proba.ravel()
        
        try:
            metrics['roc_auc'] = float(roc_auc_score(y_true, proba_positive))
        except ValueError as e:
            logger.warning(f"Could not calculate ROC-AUC: {e}")
            metrics['roc_auc'] = None
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    metrics['confusion_matrix'] = cm.tolist()
    
    # Classification report
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    metrics['classification_report'] = report
    
    logger.info(f"Metrics calculated: Accuracy={metrics['accuracy']:.4f}, F1={metrics['f1']:.4f}")
    
    return metrics


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: List[str] = ['Negative', 'Positive'],
    normalize: bool = False,
    title: str = 'Confusion Matrix',
    cmap: str = 'Blues',
    save_path: Optional[Path] = None,
    figsize: tuple = (8, 6)
) -> None:
    """
    Plot confusion matrix.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        classes: Class names (default: ['Negative', 'Positive'])
        normalize: Whether to normalize counts (default: False)
        title: Plot title
        cmap: Colormap name
        save_path: Path to save figure (optional)
        figsize: Figure size
        
    Example:
        >>> plot_confusion_matrix(y_true, y_pred, save_path='results/plots/cm.png')
    """
    cm = confusion_matrix(y_true, y_pred)
    
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2%'
    else:
        fmt = 'd'
    
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        cm,
        annot=True,
        fmt=fmt,
        cmap=cmap,
        xticklabels=classes,
        yticklabels=classes,
        ax=ax,
        cbar_kws={'label': 'Count' if not normalize else 'Proportion'}
    )
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_xlabel('Predicted Label', fontsize=12)
    
    plt.tight_layout()
    
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Confusion matrix saved to {save_path}")
    
    plt.show()


def plot_roc_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    title: str = 'ROC Curve',
    save_path: Optional[Path] = None,
    figsize: tuple = (8, 6)
) -> None:
    """
    Plot ROC curve.
    
    Args:
        y_true: True labels
        y_proba: Prediction probabilities for positive class
        title: Plot title
        save_path: Path to save figure (optional)
        figsize: Figure size
        
    Example:
        >>> plot_roc_curve(y_true, y_proba[:, 1], save_path='results/plots/roc.png')
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    ax.plot(fpr, tpr, linewidth=2, label=f'ROC curve (AUC = {auc:.4f})')
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random classifier')
    
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='lower right')
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"ROC curve saved to {save_path}")
    
    plt.show()


def print_metrics_summary(metrics: Dict[str, Any], model_name: str = 'Model') -> None:
    """
    Print formatted metrics summary.
    
    Args:
        metrics: Metrics dictionary from calculate_metrics()
        model_name: Name of the model
        
    Example:
        >>> metrics = calculate_metrics(y_true, y_pred)
        >>> print_metrics_summary(metrics, 'BERT')
    """
    print(f"\n{'='*60}")
    print(f"{model_name} Performance Metrics")
    print('='*60)
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-Score:  {metrics['f1']:.4f}")
    
    if 'roc_auc' in metrics and metrics['roc_auc'] is not None:
        print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
    
    print('='*60)
    print()
    
    # Print classification report
    if 'classification_report' in metrics:
        print("Per-Class Metrics:")
        print('-'*60)
        report = metrics['classification_report']
        
        for label in ['0', '1']:
            if label in report:
                print(f"Class {label}:")
                print(f"  Precision: {report[label]['precision']:.4f}")
                print(f"  Recall:    {report[label]['recall']:.4f}")
                print(f"  F1-Score:  {report[label]['f1-score']:.4f}")
                print(f"  Support:   {int(report[label]['support'])}")
                print()
