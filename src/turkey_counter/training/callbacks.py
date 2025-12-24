"""Training callbacks for model checkpointing and early stopping."""

import logging
from pathlib import Path
from typing import Optional

import torch

from turkey_counter.models.base import BaseModel

logger = logging.getLogger(__name__)


class EarlyStopping:
    """Early stopping callback to stop training when validation loss stops improving.
    
    Args:
        patience: Number of epochs to wait before stopping
        min_delta: Minimum change to qualify as improvement
    """
    
    def __init__(self, patience: int = 10, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
    
    def step(self, val_loss: float) -> bool:
        """Check if training should stop.
        
        Args:
            val_loss: Current validation loss
            
        Returns:
            True if training should stop, False otherwise
        """
        if self.best_loss is None:
            self.best_loss = val_loss
            return False
        
        if val_loss < self.best_loss - self.min_delta:
            # Improvement
            self.best_loss = val_loss
            self.counter = 0
            return False
        else:
            # No improvement
            self.counter += 1
            logger.info(f"EarlyStopping counter: {self.counter}/{self.patience}")
            
            if self.counter >= self.patience:
                return True
        
        return False


class ModelCheckpoint:
    """Model checkpointing callback.
    
    Args:
        save_best_only: Whether to save only the best model
        monitor: Metric to monitor ('val_loss')
        mode: 'min' or 'max' for best value selection
    """
    
    def __init__(
        self,
        save_best_only: bool = True,
        monitor: str = "val_loss",
        mode: str = "min",
    ):
        self.save_best_only = save_best_only
        self.monitor = monitor
        self.mode = mode
        self.best_value = float("inf") if mode == "min" else float("-inf")
    
    def _is_improvement(self, value: float) -> bool:
        """Check if current value is an improvement.
        
        Args:
            value: Current metric value
            
        Returns:
            True if improvement, False otherwise
        """
        if self.mode == "min":
            return value < self.best_value
        else:
            return value > self.best_value
    
    def step(
        self, model: BaseModel, metric_value: float, save_path: Path
    ) -> None:
        """Save checkpoint if conditions are met.
        
        Args:
            model: Model to save
            metric_value: Current metric value
            save_path: Path to save checkpoint
        """
        if not self.save_best_only:
            # Always save
            model.save(save_path)
            logger.info(f"Checkpoint saved to {save_path}")
        else:
            # Save only if improvement
            if self._is_improvement(metric_value):
                self.best_value = metric_value
                model.save(save_path)
                logger.info(
                    f"Best model saved to {save_path} "
                    f"({self.monitor}={metric_value:.4f})"
                )
