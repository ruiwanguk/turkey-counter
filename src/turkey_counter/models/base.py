"""Abstract base class for turkey counting models."""

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class BaseModel(ABC, nn.Module):
    """Abstract base class for all turkey counting models.
    
    Provides common interface for training, inference, and model management.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize base model.
        
        Args:
            config: Model configuration dictionary
        """
        super().__init__()
        self.config = config
        self.model_name = self.__class__.__name__
        
        logger.info(f"Initializing {self.model_name} with config: {config}")
    
    @abstractmethod
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass through the model.
        
        Args:
            x: Input image tensor (B, C, H, W)
            
        Returns:
            Dictionary containing model outputs (e.g., boxes, scores, count)
        """
        pass
    
    @abstractmethod
    def compute_loss(
        self, predictions: Dict[str, torch.Tensor], targets: Dict[str, Any]
    ) -> torch.Tensor:
        """Compute loss for training.
        
        Args:
            predictions: Model predictions
            targets: Ground truth targets
            
        Returns:
            Loss tensor
        """
        pass
    
    def save(self, path: Path) -> None:
        """Save model weights and configuration.
        
        Args:
            path: Path to save model
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        
        save_dict = {
            "model_state_dict": self.state_dict(),
            "config": self.config,
            "model_name": self.model_name,
        }
        
        torch.save(save_dict, path)
        logger.info(f"Model saved to {path}")
    
    def load(self, path: Path) -> None:
        """Load model weights.
        
        Args:
            path: Path to saved model
        """
        checkpoint = torch.load(path, map_location="cpu")
        self.load_state_dict(checkpoint["model_state_dict"])
        logger.info(f"Model loaded from {path}")
    
    @property
    def num_parameters(self) -> int:
        """Get total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def __repr__(self) -> str:
        """String representation of model."""
        return (
            f"{self.model_name}("
            f"parameters={self.num_parameters:,}, "
            f"config={self.config})"
        )
