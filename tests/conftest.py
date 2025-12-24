"""Pytest configuration and shared fixtures."""

import pytest
import numpy as np
import torch
from pathlib import Path


@pytest.fixture
def sample_image():
    """Create a sample image for testing."""
    return np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)


@pytest.fixture
def sample_tensor():
    """Create a sample tensor for testing."""
    return torch.randn(1, 3, 640, 640)


@pytest.fixture
def sample_annotations():
    """Create sample annotations for testing."""
    return {
        "image_name": "test_image.jpg",
        "count": 5,
        "boxes": [[100, 100, 200, 200], [300, 300, 400, 400]],
        "labels": [1, 1],
    }


@pytest.fixture
def temp_data_dir(tmp_path):
    """Create a temporary data directory structure."""
    data_dir = tmp_path / "data"
    (data_dir / "raw").mkdir(parents=True)
    (data_dir / "processed").mkdir(parents=True)
    (data_dir / "annotations").mkdir(parents=True)
    return data_dir


@pytest.fixture
def model_config():
    """Create a sample model configuration."""
    return {
        "architecture": "fasterrcnn",
        "backbone": "resnet50",
        "pretrained": False,
        "num_classes": 2,
        "confidence_threshold": 0.5,
        "nms_threshold": 0.4,
    }
