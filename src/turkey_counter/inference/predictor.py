"""Turkey counting predictor for inference."""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from turkey_counter.inference.postprocess import post_process_predictions
from turkey_counter.inference.visualizer import Visualizer
from turkey_counter.models.detector import TurkeyDetector
from turkey_counter.utils.config import Config, load_config
from turkey_counter.utils.io import get_image_paths, load_image

logger = logging.getLogger(__name__)


class TurkeyPredictor:
    """Turkey counter predictor for production inference.
    
    Args:
        model_path: Path to trained model checkpoint
        config_path: Optional path to inference configuration
        device: Device to run inference on
    """
    
    def __init__(
        self,
        model_path: Path,
        config_path: Optional[Path] = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.device = device
        
        # Load config
        if config_path:
            self.config = load_config(config_path)
        else:
            self.config = None
        
        # Load model
        self.model = self._load_model(model_path)
        self.model.eval()
        self.model.to(device)
        
        # Create visualizer
        self.visualizer = Visualizer()
        
        logger.info(f"Predictor initialized on {device}")
    
    def _load_model(self, model_path: Path):
        """Load trained model from checkpoint.
        
        Args:
            model_path: Path to model checkpoint
            
        Returns:
            Loaded model
        """
        logger.info(f"Loading model from {model_path}")
        
        checkpoint = torch.load(model_path, map_location="cpu")
        config = checkpoint["config"]
        
        # Create model based on saved config
        model = TurkeyDetector(config)
        model.load(model_path)
        
        return model
    
    def predict_single(
        self,
        image_path: Path,
        confidence_threshold: float = 0.5,
        visualize: bool = False,
    ) -> Dict[str, Any]:
        """Run inference on a single image.
        
        Args:
            image_path: Path to image file
            confidence_threshold: Minimum confidence threshold
            visualize: Whether to save visualization
            
        Returns:
            Dictionary with predictions
        """
        logger.info(f"Running inference on {image_path}")
        
        # Load and preprocess image
        image = load_image(image_path)
        
        # TODO: Add preprocessing
        # For now, assume image is ready
        
        # Convert to tensor
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).float()
        image_tensor = image_tensor.unsqueeze(0).to(self.device)
        
        # Run inference
        with torch.no_grad():
            predictions = self.model(image_tensor)
        
        # Post-process
        result = post_process_predictions(
            predictions[0], confidence_threshold=confidence_threshold
        )
        
        # Visualize if requested
        if visualize:
            vis_path = image_path.parent / f"{image_path.stem}_prediction.jpg"
            self.visualizer.draw_predictions(image, result, vis_path)
        
        return result
    
    def predict_batch(
        self,
        image_dir: Path,
        confidence_threshold: float = 0.5,
        visualize: bool = False,
    ) -> Dict[str, Dict[str, Any]]:
        """Run inference on directory of images.
        
        Args:
            image_dir: Directory containing images
            confidence_threshold: Minimum confidence threshold
            visualize: Whether to save visualizations
            
        Returns:
            Dictionary mapping image paths to predictions
        """
        logger.info(f"Running batch inference on {image_dir}")
        
        image_paths = get_image_paths(image_dir)
        results = {}
        
        for image_path in image_paths:
            result = self.predict_single(
                image_path,
                confidence_threshold=confidence_threshold,
                visualize=visualize,
            )
            results[str(image_path)] = result
        
        logger.info(f"Processed {len(results)} images")
        
        return results
