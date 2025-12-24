# System Architecture

## Overview

The Turkey Counter system follows a modular architecture with clear separation of concerns.

## Component Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                         CLI / API                            │
│                    (turkey_counter.__main__)                 │
└────────────────────┬────────────────────────────────────────┘
                     │
        ┌────────────┼────────────┐
        │            │            │
        ▼            ▼            ▼
   ┌────────┐  ┌──────────┐  ┌──────────┐
   │Training│  │Inference │  │Evaluation│
   └────┬───┘  └─────┬────┘  └────┬─────┘
        │            │            │
        └────────────┼────────────┘
                     │
                     ▼
              ┌──────────┐
              │  Models  │
              └─────┬────┘
                    │
                    ▼
              ┌──────────┐
              │   Data   │
              └──────────┘
```

## Data Flow

### Training
1. Load images and annotations
2. Preprocess and augment
3. Create batches
4. Forward pass → Compute loss
5. Backward pass → Update weights
6. Validate → Save checkpoint

### Inference
1. Load trained model
2. Load and preprocess image
3. Forward pass
4. Post-process predictions
5. Visualize results

## Design Patterns

- **Strategy Pattern**: Multiple model architectures
- **Template Method**: BaseModel abstract class
- **Factory Pattern**: Model creation from config
- **Observer Pattern**: Training callbacks
- **Singleton Pattern**: Configuration management

## Extension Points

- Add new model architectures by extending `BaseModel`
- Add new preprocessing steps in `preprocessors.py`
- Add new augmentation techniques in `augmentation.py`
- Add new loss functions in `losses.py`
- Add new evaluation metrics in `evaluation/metrics.py`
