"""Unit tests for data loading and preprocessing."""

import numpy as np
import pytest

from turkey_counter.data.preprocessors import ImagePreprocessor
from turkey_counter.utils.config import PreprocessingConfig


def test_image_preprocessor_initialization():
    """Test ImagePreprocessor initialization."""
    config = PreprocessingConfig(
        image_size=(640, 640),
        normalize_mean=(0.485, 0.456, 0.406),
        normalize_std=(0.229, 0.224, 0.225),
    )
    
    preprocessor = ImagePreprocessor(config)
    
    assert preprocessor.target_size == (640, 640)
    assert len(preprocessor.normalize_mean) == 3
    assert len(preprocessor.normalize_std) == 3


def test_image_preprocessing(sample_image):
    """Test image preprocessing pipeline."""
    config = PreprocessingConfig(
        image_size=(640, 640),
        normalize_mean=(0.485, 0.456, 0.406),
        normalize_std=(0.229, 0.224, 0.225),
    )
    
    preprocessor = ImagePreprocessor(config)
    processed = preprocessor.preprocess(sample_image)
    
    # Check output shape
    assert processed.shape == (640, 640, 3)
    
    # Check normalization (should be approximately centered around 0)
    assert processed.dtype == np.float32
    assert -10 < processed.mean() < 10  # Roughly centered after normalization


def test_image_resize(sample_image):
    """Test image resizing."""
    config = PreprocessingConfig(image_size=(512, 512))
    preprocessor = ImagePreprocessor(config)
    
    # Manually call resize
    resized = preprocessor._resize(sample_image)
    
    assert resized.shape == (512, 512, 3)


def test_denormalization(sample_image):
    """Test image denormalization."""
    config = PreprocessingConfig()
    preprocessor = ImagePreprocessor(config)
    
    # Preprocess then denormalize
    processed = preprocessor.preprocess(sample_image)
    denormalized = preprocessor.denormalize(processed)
    
    # Should be uint8 in [0, 255] range
    assert denormalized.dtype == np.uint8
    assert denormalized.min() >= 0
    assert denormalized.max() <= 255
