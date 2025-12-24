"""Ensemble model combining multiple counting strategies."""

import logging
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn

from turkey_counter.models.base import BaseModel

logger = logging.getLogger(__name__)


class EnsembleCounter(nn.Module):
    """Ensemble model combining predictions from multiple models.
    
    Combines detector-based and regression-based approaches for robust counting.
    
    Args:
        models: List of model instances to ensemble
        weights: Optional weights for each model (default: equal weights)
    """
    
    def __init__(self, models: List[BaseModel], weights: List[float] = None):
        super().__init__()
        
        self.models = nn.ModuleList(models)
        
        if weights is None:
            self.weights = [1.0 / len(models)] * len(models)
        else:
            if len(weights) != len(models):
                raise ValueError("Number of weights must match number of models")
            # Normalize weights
            total = sum(weights)
            self.weights = [w / total for w in weights]
        
        logger.info(
            f"Initialized ensemble with {len(models)} models and weights {self.weights}"
        )
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass through ensemble.
        
        Args:
            x: Input image tensor (B, C, H, W)
            
        Returns:
            Dictionary containing ensemble predictions
        """
        predictions = []
        
        # Get predictions from each model
        for model in self.models:
            model.eval()
            with torch.no_grad():
                pred = model(x)
                predictions.append(pred)
        
        # Combine counts using weighted average
        counts = []
        for pred, weight in zip(predictions, self.weights):
            if isinstance(pred, list):
                # Detection model output (list of dicts)
                batch_counts = torch.tensor([p["count"] for p in pred])
            else:
                # Regression model output (dict with tensor)
                batch_counts = pred["count"]
            
            counts.append(batch_counts * weight)
        
        ensemble_count = sum(counts)
        
        return {
            "count": ensemble_count,
            "individual_predictions": predictions,
        }
    
    def save(self, path: Path) -> None:
        """Save ensemble models.
        
        Args:
            path: Directory to save models
        """
        path.mkdir(parents=True, exist_ok=True)
        
        # Save each model
        for i, model in enumerate(self.models):
            model_path = path / f"model_{i}.pt"
            model.save(model_path)
        
        # Save ensemble metadata
        metadata = {
            "num_models": len(self.models),
            "weights": self.weights,
        }
        torch.save(metadata, path / "ensemble_metadata.pt")
        
        logger.info(f"Ensemble saved to {path}")
    
    @classmethod
    def load(cls, path: Path, model_classes: List[type]) -> "EnsembleCounter":
        """Load ensemble from directory.
        
        Args:
            path: Directory containing saved models
            model_classes: List of model class types in same order as saved
            
        Returns:
            Loaded ensemble model
        """
        # Load metadata
        metadata = torch.load(path / "ensemble_metadata.pt")
        
        # Load each model
        models = []
        for i, model_class in enumerate(model_classes):
            model_path = path / f"model_{i}.pt"
            checkpoint = torch.load(model_path)
            model = model_class(checkpoint["config"])
            model.load(model_path)
            models.append(model)
        
        # Create ensemble
        ensemble = cls(models, weights=metadata["weights"])
        
        logger.info(f"Ensemble loaded from {path}")
        
        return ensemble
