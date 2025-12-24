"""Unit tests for utility functions."""

import json
import numpy as np
import pytest
from pathlib import Path

from turkey_counter.utils.config import Config, load_config, save_config
from turkey_counter.utils.io import load_annotations, save_annotations


def test_config_defaults():
    """Test default configuration values."""
    config = Config()
    
    assert config.preprocessing.image_size == (640, 640)
    assert config.training.batch_size == 16
    assert config.model.num_classes == 1


def test_config_save_load(tmp_path):
    """Test configuration save and load."""
    config = Config()
    config_path = tmp_path / "config.yaml"
    
    # Save
    save_config(config, config_path)
    assert config_path.exists()
    
    # Load
    loaded_config = load_config(config_path)
    
    assert loaded_config.preprocessing.image_size == config.preprocessing.image_size
    assert loaded_config.training.batch_size == config.training.batch_size


def test_annotations_save_load(tmp_path, sample_annotations):
    """Test annotation save and load."""
    annotation_path = tmp_path / "annotation.json"
    
    # Save
    save_annotations(sample_annotations, annotation_path)
    assert annotation_path.exists()
    
    # Load
    loaded_annotations = load_annotations(annotation_path)
    
    assert loaded_annotations["image_name"] == sample_annotations["image_name"]
    assert loaded_annotations["count"] == sample_annotations["count"]
    assert len(loaded_annotations["boxes"]) == len(sample_annotations["boxes"])
