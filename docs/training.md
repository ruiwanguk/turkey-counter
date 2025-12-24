# Training Guide

## Prerequisites

- Prepared and annotated dataset
- Sufficient compute resources (GPU recommended)
- Configuration file

## Training Workflow

### 1. Data Preparation

```bash
# Organize data
data/
├── raw/modern/
├── raw/historical/
└── annotations/
```

### 2. Configuration

Create or modify a configuration file:

```yaml
# configs/model/my_config.yaml
model:
  architecture: "fasterrcnn"
  backbone: "resnet50"
  pretrained: true

training:
  batch_size: 8
  num_epochs: 100
  learning_rate: 0.001
  optimizer: "adamw"
```

### 3. Launch Training

```bash
python scripts/train.py \
    --config configs/model/my_config.yaml \
    --data-dir data/raw \
    --output-dir models/checkpoints \
    --log-level INFO
```

### 4. Monitor Training

Training progress is logged to console and optionally to file:

```
Epoch 1/100
Training: 100%|████████| 50/50 [00:45<00:00]
Train loss: 0.8234
Validation: 100%|████████| 10/10 [00:05<00:00]
Val loss: 0.7123
Best model saved (val_loss=0.7123)
```

### 5. Evaluation

After training, evaluate on test set:

```bash
python scripts/evaluate.py \
    --model models/checkpoints/best_model.pt \
    --data-dir data/test \
    --output evaluation.md
```

## Best Practices

### Hyperparameter Tuning

- Start with default configurations
- Adjust learning rate (try 1e-3, 1e-4, 1e-5)
- Experiment with batch size (limited by GPU memory)
- Try different optimizers (Adam, AdamW, SGD)

### Data Augmentation

For limited data:
- Increase augmentation strength
- Use horizontal flips
- Add rotation and scaling
- Adjust brightness/contrast

### Early Stopping

- Set appropriate patience (10-20 epochs)
- Monitor validation loss
- Save best model based on validation metrics

### Transfer Learning

- Use pretrained backbones when possible
- Fine-tune with lower learning rate
- Freeze early layers if data is limited

## Troubleshooting

### Out of Memory

- Reduce batch size
- Use gradient accumulation
- Reduce image size
- Use mixed precision training

### Overfitting

- Increase data augmentation
- Add dropout
- Reduce model capacity
- Use weight decay
- Early stopping

### Underfitting

- Increase model capacity
- Reduce regularization
- Train longer
- Check data quality

### Slow Training

- Use GPU if available
- Increase batch size
- Use multiple workers for data loading
- Profile code to find bottlenecks
