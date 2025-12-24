# Turkey Counter Documentation

## Overview

Turkey Counter is a production-ready computer vision application designed to count turkeys in images. It supports both modern high-quality images and low-quality historical images from the early 20th century.

## Key Features

- Multiple counting approaches (detection, regression, density estimation)
- Specialized preprocessing for historical images
- Modular and extensible architecture
- Comprehensive testing and type hints
- Production-ready with logging and configuration management

## Architecture

### Models

The system provides three main model architectures:

1. **TurkeyDetector**: Faster R-CNN based object detection
2. **TurkeyCounter**: Regression-based direct count prediction
3. **DensityCounter**: Density map estimation

### Data Pipeline

1. **Loading**: Raw images from disk
2. **Preprocessing**: Resizing, normalization
3. **Enhancement**: CLAHE, denoising for historical images
4. **Augmentation**: Training-time augmentations
5. **Batching**: DataLoader with configurable batch size

### Training Pipeline

1. **Configuration**: YAML-based configuration
2. **Model Creation**: Based on config specifications
3. **Training Loop**: Optimizer, scheduler, loss computation
4. **Validation**: Periodic evaluation on validation set
5. **Checkpointing**: Save best models based on validation loss
6. **Early Stopping**: Stop if no improvement

### Inference Pipeline

1. **Model Loading**: Load trained checkpoint
2. **Preprocessing**: Apply same preprocessing as training
3. **Prediction**: Forward pass through model
4. **Post-processing**: NMS, confidence filtering
5. **Visualization**: Draw bounding boxes and counts

## Usage Examples

See README.md for detailed usage examples.

## API Reference

See individual module documentation for API details.
