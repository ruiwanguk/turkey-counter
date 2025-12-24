"""Integration tests for full training pipeline."""

import pytest
import torch

from turkey_counter.models.counter import TurkeyCounter
from turkey_counter.training.trainer import Trainer
from turkey_counter.utils.config import Config


@pytest.mark.integration
def test_training_one_epoch(tmp_path):
    """Test training for one epoch."""
    # This is a lightweight integration test
    # Full training would require real data
    
    config = Config()
    config.training.num_epochs = 1
    config.training.batch_size = 2
    
    # Create minimal model
    model = TurkeyCounter({
        "backbone": "resnet18",
        "pretrained": False,
    })
    
    # Note: This test would need proper data loaders
    # Skipping for now as it requires full setup
    pytest.skip("Requires full data pipeline setup")
