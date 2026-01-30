# Models Directory

This directory contains trained models and checkpoints.

## Structure

- **checkpoints/**: Training checkpoints saved during training
  - Named as: `{model_name}_epoch_{epoch}.pt`
  - Contains: model state, optimizer state, training history
  
- **final/**: Final trained models for evaluation
  - Named as: `{model_name}_best.pt` or `{model_name}_final.pt`
  - Used for inference and interpretability analysis

## Model Naming Convention

```
{model_type}_{dataset}_{timestamp}.pt

Examples:
- bert_imdb_20260131_best.pt
- roberta_imdb_20260131_epoch_3.pt
- lstm_imdb_20260131_final.pt
```

## Loading Models

```python
import torch
from transformers import AutoModelForSequenceClassification

# Load Hugging Face model
model = AutoModelForSequenceClassification.from_pretrained('models/final/bert')

# Load PyTorch checkpoint
checkpoint = torch.load('models/checkpoints/bert_epoch_2.pt')
model.load_state_dict(checkpoint['model_state_dict'])
```

## Notes

- Large model files (.pt, .pth, .bin) are ignored by git (.gitignore)
- Checkpoints should be saved after each epoch during training
- Best model (based on validation loss) should be saved separately
