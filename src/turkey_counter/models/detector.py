"""Object detection model for turkey detection using YOLO-style architecture."""

import logging
from typing import Any, Dict, List

import torch
import torch.nn as nn
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from turkey_counter.models.base import BaseModel

logger = logging.getLogger(__name__)


class TurkeyDetector(BaseModel):
    """Object detection model for detecting individual turkeys.
    
    Uses Faster R-CNN with ResNet50 backbone for robust turkey detection.
    
    Args:
        config: Model configuration dictionary
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        
        # Get config parameters
        num_classes = config.get("num_classes", 2)  # turkey + background
        pretrained = config.get("pretrained", True)
        backbone = config.get("backbone", "resnet50")
        
        # Load pretrained Faster R-CNN model
        if pretrained:
            logger.info("Loading pretrained Faster R-CNN model")
            self.model = fasterrcnn_resnet50_fpn(pretrained=True)
        else:
            self.model = fasterrcnn_resnet50_fpn(pretrained=False, num_classes=num_classes)
        
        # Replace box predictor head for our number of classes
        in_features = self.model.roi_heads.box_predictor.cls_score.in_features
        self.model.roi_heads.box_predictor = FastRCNNPredictor(
            in_features, num_classes
        )
        
        logger.info(
            f"Initialized TurkeyDetector with {self.num_parameters:,} parameters"
        )
    
    def forward(self, images: torch.Tensor, targets: List[Dict[str, torch.Tensor]] = None) -> Dict[str, torch.Tensor]:
        """Forward pass through the detection model.
        
        Args:
            images: Input image tensor (B, C, H, W)
            targets: Optional ground truth targets for training
            
        Returns:
            Dictionary containing boxes, labels, scores, and count
        """
        # During training, model returns losses
        if self.training and targets is not None:
            loss_dict = self.model(images, targets)
            return loss_dict
        
        # During inference, model returns predictions
        self.model.eval()
        with torch.no_grad():
            predictions = self.model(images)
        
        # Post-process predictions to add count
        for pred in predictions:
            pred["count"] = len(pred["boxes"])
        
        return predictions
    
    def compute_loss(
        self, predictions: Dict[str, torch.Tensor], targets: Dict[str, Any]
    ) -> torch.Tensor:
        """Compute detection loss.
        
        Note: Faster R-CNN computes losses internally during forward pass in training mode.
        
        Args:
            predictions: Model predictions (contains losses when in training mode)
            targets: Ground truth targets (not used, included for interface compatibility)
            
        Returns:
            Total loss tensor
        """
        # Sum all loss components
        total_loss = sum(predictions.values())
        return total_loss
    
    def predict(
        self, images: torch.Tensor, confidence_threshold: float = 0.5
    ) -> List[Dict[str, Any]]:
        """Run inference and filter predictions by confidence.
        
        Args:
            images: Input image tensor
            confidence_threshold: Minimum confidence score
            
        Returns:
            List of filtered predictions
        """
        self.eval()
        with torch.no_grad():
            predictions = self.model(images)
        
        # Filter by confidence
        filtered_preds = []
        for pred in predictions:
            mask = pred["scores"] >= confidence_threshold
            filtered_pred = {
                "boxes": pred["boxes"][mask],
                "scores": pred["scores"][mask],
                "labels": pred["labels"][mask],
                "count": mask.sum().item(),
            }
            filtered_preds.append(filtered_pred)
        
        return filtered_preds
