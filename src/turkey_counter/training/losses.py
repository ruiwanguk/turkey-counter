"""Custom loss functions for turkey counting."""

import logging

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class CountLoss(nn.Module):
    """Combined loss for count prediction.
    
    Combines MAE and MSE for robust count estimation.
    
    Args:
        mae_weight: Weight for MAE component
        mse_weight: Weight for MSE component
    """
    
    def __init__(self, mae_weight: float = 0.7, mse_weight: float = 0.3):
        super().__init__()
        self.mae_weight = mae_weight
        self.mse_weight = mse_weight
    
    def forward(
        self, pred_count: torch.Tensor, target_count: torch.Tensor
    ) -> torch.Tensor:
        """Compute combined count loss.
        
        Args:
            pred_count: Predicted counts
            target_count: Ground truth counts
            
        Returns:
            Combined loss
        """
        mae = nn.functional.l1_loss(pred_count, target_count)
        mse = nn.functional.mse_loss(pred_count, target_count)
        
        total_loss = self.mae_weight * mae + self.mse_weight * mse
        
        return total_loss


class DensityLoss(nn.Module):
    """Loss for density map prediction.
    
    Args:
        count_weight: Weight for count loss
        density_weight: Weight for density map loss
    """
    
    def __init__(self, count_weight: float = 1.0, density_weight: float = 0.5):
        super().__init__()
        self.count_weight = count_weight
        self.density_weight = density_weight
    
    def forward(
        self,
        pred_density: torch.Tensor,
        target_density: torch.Tensor,
        pred_count: torch.Tensor,
        target_count: torch.Tensor,
    ) -> torch.Tensor:
        """Compute density loss.
        
        Args:
            pred_density: Predicted density map
            target_density: Ground truth density map
            pred_count: Predicted count
            target_count: Ground truth count
            
        Returns:
            Combined density loss
        """
        # Density map MSE
        density_loss = nn.functional.mse_loss(pred_density, target_density)
        
        # Count MAE
        count_loss = nn.functional.l1_loss(pred_count, target_count)
        
        total_loss = (
            self.density_weight * density_loss + self.count_weight * count_loss
        )
        
        return total_loss
