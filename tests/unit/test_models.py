"""Unit tests for model architectures."""

import pytest
import torch

from turkey_counter.models.counter import TurkeyCounter, DensityCounter
from turkey_counter.models.detector import TurkeyDetector


def test_turkey_detector_initialization(model_config):
    """Test TurkeyDetector initialization."""
    model = TurkeyDetector(model_config)
    
    assert model is not None
    assert model.num_parameters > 0


def test_turkey_counter_initialization():
    """Test TurkeyCounter initialization."""
    config = {
        "backbone": "resnet18",
        "pretrained": False,
        "dropout": 0.5,
    }
    
    model = TurkeyCounter(config)
    
    assert model is not None
    assert model.num_parameters > 0


def test_density_counter_initialization():
    """Test DensityCounter initialization."""
    config = {}
    
    model = DensityCounter(config)
    
    assert model is not None
    assert model.num_parameters > 0


def test_turkey_counter_forward(sample_tensor):
    """Test TurkeyCounter forward pass."""
    config = {
        "backbone": "resnet18",
        "pretrained": False,
        "dropout": 0.5,
    }
    
    model = TurkeyCounter(config)
    model.eval()
    
    with torch.no_grad():
        output = model(sample_tensor)
    
    assert "count" in output
    assert output["count"].shape == (1,)
    assert output["count"].item() >= 0  # Count should be non-negative


def test_density_counter_forward(sample_tensor):
    """Test DensityCounter forward pass."""
    config = {}
    
    model = DensityCounter(config)
    model.eval()
    
    with torch.no_grad():
        output = model(sample_tensor)
    
    assert "count" in output
    assert "density_map" in output
    assert output["count"].shape == (1,)
    assert output["count"].item() >= 0


def test_model_save_load(tmp_path, model_config):
    """Test model save and load."""
    model = TurkeyCounter({"backbone": "resnet18", "pretrained": False})
    
    # Save model
    save_path = tmp_path / "model.pt"
    model.save(save_path)
    
    assert save_path.exists()
    
    # Load model
    model2 = TurkeyCounter({"backbone": "resnet18", "pretrained": False})
    model2.load(save_path)
    
    # Check parameters match
    for p1, p2 in zip(model.parameters(), model2.parameters()):
        assert torch.allclose(p1, p2)
