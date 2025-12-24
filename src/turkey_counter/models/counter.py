"""Regression-based counter model for direct count prediction."""

import logging
from typing import Any, Dict

import torch
import torch.nn as nn
import torchvision.models as models

from turkey_counter.models.base import BaseModel

logger = logging.getLogger(__name__)


class TurkeyCounter(BaseModel):
    """Regression model for direct turkey count prediction.
    
    Uses CNN backbone (ResNet) with regression head to predict count directly
    from image features. Useful for crowded scenes where detection is difficult.
    
    Args:
        config: Model configuration dictionary
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        
        # Get config parameters
        backbone_name = config.get("backbone", "resnet50")
        pretrained = config.get("pretrained", True)
        dropout_rate = config.get("dropout", 0.5)
        
        # Load backbone
        if backbone_name == "resnet50":
            self.backbone = models.resnet50(pretrained=pretrained)
            backbone_out_features = 2048
        elif backbone_name == "resnet34":
            self.backbone = models.resnet34(pretrained=pretrained)
            backbone_out_features = 512
        elif backbone_name == "resnet18":
            self.backbone = models.resnet18(pretrained=pretrained)
            backbone_out_features = 512
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")
        
        # Remove final classification layer
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])
        
        # Regression head
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(backbone_out_features, 512),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 1),  # Output: single count value
        )
        
        logger.info(
            f"Initialized TurkeyCounter with {backbone_name} backbone "
            f"({self.num_parameters:,} parameters)"
        )
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass through the counter model.
        
        Args:
            x: Input image tensor (B, C, H, W)
            
        Returns:
            Dictionary containing predicted count
        """
        # Extract features
        features = self.backbone(x)
        
        # Predict count (ensure non-negative)
        count = self.regressor(features).squeeze(-1)
        count = torch.relu(count)  # Ensure non-negative counts
        
        return {"count": count}
    
    def compute_loss(
        self, predictions: Dict[str, torch.Tensor], targets: Dict[str, Any]
    ) -> torch.Tensor:
        """Compute regression loss (MSE or MAE).
        
        Args:
            predictions: Model predictions containing 'count'
            targets: Ground truth targets containing 'count'
            
        Returns:
            Loss tensor
        """
        pred_count = predictions["count"]
        target_count = targets["count"].float()
        
        # Mean Absolute Error (MAE) - more robust for count prediction
        loss = nn.functional.l1_loss(pred_count, target_count)
        
        return loss


class DensityCounter(BaseModel):
    """Density map-based counter using crowd counting techniques.
    
    Generates a density map and integrates to get total count.
    Works well for crowded scenes with overlapping turkeys.
    
    Args:
        config: Model configuration dictionary
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        
        # Encoder (downsampling path)
        self.encoder = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            # Block 2
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            # Block 3
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        
        # Decoder (upsampling path)
        self.decoder = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
            
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
            
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
        )
        
        # Density map output
        self.density_head = nn.Sequential(
            nn.Conv2d(32, 1, kernel_size=1),
            nn.ReLU(inplace=True),  # Ensure non-negative density
        )
        
        logger.info(
            f"Initialized DensityCounter ({self.num_parameters:,} parameters)"
        )
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass through the density counter model.
        
        Args:
            x: Input image tensor (B, C, H, W)
            
        Returns:
            Dictionary containing density map and count
        """
        # Encode
        features = self.encoder(x)
        
        # Decode
        upsampled = self.decoder(features)
        
        # Generate density map
        density_map = self.density_head(upsampled)
        
        # Integrate density map to get count
        count = density_map.sum(dim=(1, 2, 3))
        
        return {
            "density_map": density_map,
            "count": count,
        }
    
    def compute_loss(
        self, predictions: Dict[str, torch.Tensor], targets: Dict[str, Any]
    ) -> torch.Tensor:
        """Compute density map loss.
        
        Args:
            predictions: Model predictions containing 'count' and 'density_map'
            targets: Ground truth targets containing 'count'
            
        Returns:
            Loss tensor
        """
        pred_count = predictions["count"]
        target_count = targets["count"].float()
        
        # Count loss (MAE)
        count_loss = nn.functional.l1_loss(pred_count, target_count)
        
        return count_loss
