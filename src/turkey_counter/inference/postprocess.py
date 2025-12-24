"""Post-processing utilities for model predictions."""

import logging
from typing import Any, Dict

import torch

logger = logging.getLogger(__name__)


def post_process_predictions(
    predictions: Dict[str, torch.Tensor],
    confidence_threshold: float = 0.5,
    nms_threshold: float = 0.4,
) -> Dict[str, Any]:
    """Post-process raw model predictions.
    
    Args:
        predictions: Raw model predictions
        confidence_threshold: Minimum confidence threshold
        nms_threshold: Non-maximum suppression threshold
        
    Returns:
        Post-processed predictions
    """
    # Filter by confidence
    if "scores" in predictions:
        mask = predictions["scores"] >= confidence_threshold
        filtered_boxes = predictions["boxes"][mask]
        filtered_scores = predictions["scores"][mask]
        filtered_labels = predictions.get("labels", torch.ones(len(mask)))[mask]
    else:
        # Count-based prediction (no boxes)
        return {
            "count": int(predictions.get("count", 0)),
        }
    
    # Apply NMS if we have boxes
    if len(filtered_boxes) > 0:
        keep_indices = torchvision.ops.nms(
            filtered_boxes, filtered_scores, nms_threshold
        )
        
        final_boxes = filtered_boxes[keep_indices]
        final_scores = filtered_scores[keep_indices]
        final_labels = filtered_labels[keep_indices]
    else:
        final_boxes = filtered_boxes
        final_scores = filtered_scores
        final_labels = filtered_labels
    
    result = {
        "count": len(final_boxes),
        "boxes": final_boxes.cpu().numpy().tolist(),
        "scores": final_scores.cpu().numpy().tolist(),
        "labels": final_labels.cpu().numpy().tolist(),
    }
    
    return result


def aggregate_counts(predictions: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate count statistics across multiple predictions.
    
    Args:
        predictions: Dictionary of predictions per image
        
    Returns:
        Aggregated statistics
    """
    counts = [pred["count"] for pred in predictions.values()]
    
    import numpy as np
    
    stats = {
        "total_images": len(counts),
        "total_turkeys": sum(counts),
        "mean_count": np.mean(counts),
        "median_count": np.median(counts),
        "min_count": min(counts) if counts else 0,
        "max_count": max(counts) if counts else 0,
        "std_count": np.std(counts),
    }
    
    return stats
