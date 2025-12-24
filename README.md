# Turkey Counter

A production-ready computer vision application for counting turkeys in images, supporting both modern high-quality images and low-quality historical images from the early 20th century.

## Features

- **Multiple Detection Approaches**: Object detection (Faster R-CNN), regression-based counting, and density map estimation
- **Historical Image Support**: Specialized preprocessing for degraded historical images
- **Production Ready**: Complete with logging, configuration management, and testing
- **Extensible Architecture**: Modular design for easy addition of new models
- **Comprehensive CLI**: Train, evaluate, and predict with simple commands

## Installation

### Prerequisites

- Python 3.11 or higher
- CUDA-capable GPU (optional, but recommended for training)

### Setup

```bash
# Clone the repository
git clone <repository-url>
cd turkey-counter

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install in development mode
pip install -e .
```

## Quick Start

### Training a Model

```bash
# Train Faster R-CNN detector
python scripts/train.py \
    --config configs/model/fasterrcnn_resnet50.yaml \
    --data-dir data/raw \
    --output-dir models/checkpoints

# Train regression counter
python scripts/train.py \
    --config configs/model/counter_resnet34.yaml \
    --data-dir data/raw \
    --output-dir models/checkpoints
```

### Running Predictions

```bash
# Single image
python scripts/predict.py \
    --model models/production/best_model.pt \
    --input path/to/image.jpg \
    --visualize

# Batch prediction on directory
python scripts/predict.py \
    --model models/production/best_model.pt \
    --input path/to/images/ \
    --output results.json \
    --visualize
```

### Evaluating a Model

```bash
python scripts/evaluate.py \
    --model models/production/best_model.pt \
    --data-dir data/test \
    --output evaluation_report.md \
    --format markdown
```

## Using the Python API

```python
from turkey_counter.inference.predictor import TurkeyPredictor
from pathlib import Path

# Create predictor
predictor = TurkeyPredictor(
    model_path=Path("models/production/best_model.pt"),
    device="cuda"
)

# Predict on single image
result = predictor.predict_single(
    Path("image.jpg"),
    confidence_threshold=0.5,
    visualize=True
)

print(f"Detected {result['count']} turkeys")
```

## CLI Interface

The package provides a comprehensive command-line interface:

```bash
# Using the main CLI
python -m turkey_counter train --config <config> --data-dir <data>
python -m turkey_counter predict --model <model> --input <image>
python -m turkey_counter evaluate --model <model> --data-dir <data>
```

## Project Structure

```
turkey-counter/
├── src/turkey_counter/     # Main package
│   ├── data/               # Data loading and preprocessing
│   ├── models/             # Model architectures
│   ├── training/           # Training logic
│   ├── inference/          # Inference pipeline
│   ├── evaluation/         # Evaluation metrics
│   └── utils/              # Utilities
├── configs/                # Configuration files
├── scripts/                # Training and inference scripts
├── tests/                  # Test suite
└── docs/                   # Documentation
```

## Configuration

The project uses YAML configuration files for all settings:

- **Model configs**: `configs/model/` - Model architecture and hyperparameters
- **Preprocessing configs**: `configs/preprocessing/` - Image preprocessing pipelines
- **Inference configs**: `configs/inference/` - Inference-time settings

See individual config files for detailed options.

## Data Format

### Image Organization

```
data/
├── raw/
│   ├── modern/         # High-quality modern images
│   └── historical/     # Low-quality historical images
├── annotations/        # JSON annotation files
└── splits/            # Train/val/test split definitions
```

### Annotation Format

```json
{
  "image_name": "image001.jpg",
  "count": 5,
  "boxes": [[x1, y1, x2, y2], ...],
  "labels": [1, 1, 1, 1, 1]
}
```

## Development

### Running Tests

```bash
# Run all tests
pytest

# Run specific test file
pytest tests/unit/test_models.py

# Run with coverage
pytest --cov=turkey_counter
```

### Code Quality

```bash
# Format code
black src/ tests/

# Lint
flake8 src/ tests/

# Type checking
mypy src/
```

### Pre-commit Hooks

```bash
# Install pre-commit hooks
pre-commit install

# Run manually
pre-commit run --all-files
```

## Models

### Faster R-CNN Detector
- Object detection approach
- Detects individual turkeys with bounding boxes
- Best for well-separated turkeys

### Regression Counter
- Direct count prediction
- CNN backbone with regression head
- Good for crowded scenes

### Density Counter
- Generates density maps
- Integrates map for total count
- Best for very crowded scenes

### Ensemble
- Combines multiple models
- Weighted averaging of predictions
- Most robust approach

## Performance

Evaluation metrics on test set:

| Model | MAE | RMSE | R² |
|-------|-----|------|----|
| Faster R-CNN | TBD | TBD | TBD |
| Regression Counter | TBD | TBD | TBD |
| Density Counter | TBD | TBD | TBD |
| Ensemble | TBD | TBD | TBD |

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run tests and linting
5. Submit a pull request

## License

[Your License Here]

## Citation

If you use this code in your research, please cite:

```
[Your Citation Here]
```

## Acknowledgments

- Built with PyTorch and torchvision
- Uses Faster R-CNN implementation from torchvision
- Inspired by crowd counting literature
