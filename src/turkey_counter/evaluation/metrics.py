"""Model evaluation metrics and reporting."""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from turkey_counter.inference.predictor import TurkeyPredictor
from turkey_counter.utils.config import Config
from turkey_counter.utils.io import get_image_paths, load_annotations

logger = logging.getLogger(__name__)


def evaluate_model(
    model_path: Path,
    data_dir: Path,
    config: Optional[Config] = None,
) -> Dict[str, float]:
    """Evaluate model on test set.
    
    Args:
        model_path: Path to trained model
        data_dir: Path to test data directory
        config: Optional configuration
        
    Returns:
        Dictionary of evaluation metrics
    """
    logger.info(f"Evaluating model on {data_dir}")
    
    # Create predictor
    predictor = TurkeyPredictor(model_path, config_path=None if config is None else None)
    
    # Get test images
    image_paths = get_image_paths(data_dir)
    
    # Collect predictions and ground truth
    predictions = []
    ground_truths = []
    
    for image_path in image_paths:
        # Get prediction
        result = predictor.predict_single(image_path)
        predictions.append(result["count"])
        
        # Load ground truth
        annotation_path = image_path.parent.parent / "annotations" / f"{image_path.stem}.json"
        if annotation_path.exists():
            annotations = load_annotations(annotation_path)
            ground_truths.append(annotations.get("count", 0))
        else:
            logger.warning(f"No annotation found for {image_path}")
    
    # Convert to numpy arrays
    predictions = np.array(predictions)
    ground_truths = np.array(ground_truths)
    
    # Compute metrics
    metrics = compute_metrics(predictions, ground_truths)
    
    logger.info(f"Evaluation metrics: {metrics}")
    
    return metrics


def compute_metrics(
    predictions: np.ndarray, ground_truths: np.ndarray
) -> Dict[str, float]:
    """Compute evaluation metrics.
    
    Args:
        predictions: Predicted counts
        ground_truths: Ground truth counts
        
    Returns:
        Dictionary of metrics
    """
    # Mean Absolute Error
    mae = np.mean(np.abs(predictions - ground_truths))
    
    # Root Mean Squared Error
    rmse = np.sqrt(np.mean((predictions - ground_truths) ** 2))
    
    # R² Score
    ss_res = np.sum((ground_truths - predictions) ** 2)
    ss_tot = np.sum((ground_truths - np.mean(ground_truths)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0.0
    
    # Mean Absolute Percentage Error (handle division by zero)
    mask = ground_truths != 0
    mape = np.mean(np.abs((ground_truths[mask] - predictions[mask]) / ground_truths[mask])) * 100 if mask.any() else 0.0
    
    # Accuracy within tolerance
    tolerance = 2  # counts
    accuracy = np.mean(np.abs(predictions - ground_truths) <= tolerance) * 100
    
    metrics = {
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
        "mape": float(mape),
        "accuracy_within_2": float(accuracy),
        "mean_prediction": float(np.mean(predictions)),
        "mean_ground_truth": float(np.mean(ground_truths)),
    }
    
    return metrics
