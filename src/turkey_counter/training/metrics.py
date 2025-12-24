"""Training metrics tracking."""

import logging
from collections import defaultdict
from typing import Dict, List

import numpy as np

logger = logging.getLogger(__name__)


class MetricsTracker:
    """Track training and validation metrics across epochs."""
    
    def __init__(self):
        self.metrics: Dict[str, List[float]] = defaultdict(list)
    
    def update(self, metric_name: str, value: float) -> None:
        """Update a metric with new value.
        
        Args:
            metric_name: Name of the metric
            value: Metric value
        """
        self.metrics[metric_name].append(value)
    
    def get_latest(self, metric_name: str) -> float:
        """Get latest value of a metric.
        
        Args:
            metric_name: Name of the metric
            
        Returns:
            Latest metric value
        """
        if metric_name not in self.metrics or len(self.metrics[metric_name]) == 0:
            return float("nan")
        return self.metrics[metric_name][-1]
    
    def get_best(self, metric_name: str, mode: str = "min") -> float:
        """Get best value of a metric.
        
        Args:
            metric_name: Name of the metric
            mode: 'min' or 'max' for best value selection
            
        Returns:
            Best metric value
        """
        if metric_name not in self.metrics or len(self.metrics[metric_name]) == 0:
            return float("nan")
        
        values = self.metrics[metric_name]
        return min(values) if mode == "min" else max(values)
    
    def get_history(self, metric_name: str) -> List[float]:
        """Get full history of a metric.
        
        Args:
            metric_name: Name of the metric
            
        Returns:
            List of all metric values
        """
        return self.metrics.get(metric_name, [])
    
    def compute_mae(self, predictions: np.ndarray, targets: np.ndarray) -> float:
        """Compute Mean Absolute Error.
        
        Args:
            predictions: Predicted values
            targets: Ground truth values
            
        Returns:
            MAE value
        """
        return np.mean(np.abs(predictions - targets))
    
    def compute_rmse(self, predictions: np.ndarray, targets: np.ndarray) -> float:
        """Compute Root Mean Squared Error.
        
        Args:
            predictions: Predicted values
            targets: Ground truth values
            
        Returns:
            RMSE value
        """
        return np.sqrt(np.mean((predictions - targets) ** 2))
    
    def compute_r2(self, predictions: np.ndarray, targets: np.ndarray) -> float:
        """Compute R² score.
        
        Args:
            predictions: Predicted values
            targets: Ground truth values
            
        Returns:
            R² value
        """
        ss_res = np.sum((targets - predictions) ** 2)
        ss_tot = np.sum((targets - np.mean(targets)) ** 2)
        return 1 - (ss_res / ss_tot) if ss_tot != 0 else 0.0
