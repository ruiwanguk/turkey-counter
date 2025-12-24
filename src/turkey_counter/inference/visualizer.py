"""Visualization utilities for predictions."""

import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class Visualizer:
    """Visualizer for turkey detection and counting results."""
    
    def __init__(
        self,
        box_color: Tuple[int, int, int] = (0, 255, 0),
        box_thickness: int = 2,
        font_scale: float = 0.5,
    ):
        self.box_color = box_color
        self.box_thickness = box_thickness
        self.font_scale = font_scale
    
    def draw_predictions(
        self,
        image: np.ndarray,
        predictions: Dict[str, Any],
        output_path: Path,
    ) -> None:
        """Draw bounding boxes and count on image.
        
        Args:
            image: Input image
            predictions: Prediction dictionary
            output_path: Path to save visualization
        """
        vis_image = image.copy()
        
        # Draw bounding boxes if available
        if "boxes" in predictions and len(predictions["boxes"]) > 0:
            for box, score in zip(predictions["boxes"], predictions["scores"]):
                x1, y1, x2, y2 = map(int, box)
                
                # Draw box
                cv2.rectangle(
                    vis_image,
                    (x1, y1),
                    (x2, y2),
                    self.box_color,
                    self.box_thickness,
                )
                
                # Draw confidence score
                label = f"{score:.2f}"
                cv2.putText(
                    vis_image,
                    label,
                    (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    self.font_scale,
                    self.box_color,
                    1,
                )
        
        # Draw total count
        count = predictions.get("count", 0)
        count_text = f"Count: {count}"
        
        # Get text size for background
        (text_width, text_height), baseline = cv2.getTextSize(
            count_text,
            cv2.FONT_HERSHEY_SIMPLEX,
            self.font_scale * 2,
            2,
        )
        
        # Draw background rectangle
        cv2.rectangle(
            vis_image,
            (10, 10),
            (20 + text_width, 20 + text_height + baseline),
            (255, 255, 255),
            -1,
        )
        
        # Draw count text
        cv2.putText(
            vis_image,
            count_text,
            (15, 15 + text_height),
            cv2.FONT_HERSHEY_SIMPLEX,
            self.font_scale * 2,
            (0, 0, 255),
            2,
        )
        
        # Save visualization
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), vis_image)
        
        logger.info(f"Visualization saved to {output_path}")
    
    def create_grid(
        self,
        images: List[np.ndarray],
        predictions: List[Dict[str, Any]],
        grid_size: Tuple[int, int],
        output_path: Path,
    ) -> None:
        """Create grid visualization of multiple predictions.
        
        Args:
            images: List of images
            predictions: List of prediction dictionaries
            grid_size: Grid dimensions (rows, cols)
            output_path: Path to save grid
        """
        rows, cols = grid_size
        num_images = min(len(images), rows * cols)
        
        if num_images == 0:
            return
        
        # Get max dimensions
        max_h = max(img.shape[0] for img in images[:num_images])
        max_w = max(img.shape[1] for img in images[:num_images])
        
        # Create grid canvas
        grid_h = max_h * rows
        grid_w = max_w * cols
        grid = np.zeros((grid_h, grid_w, 3), dtype=np.uint8)
        
        # Fill grid
        for idx in range(num_images):
            row = idx // cols
            col = idx % cols
            
            # Draw predictions on image
            vis_img = images[idx].copy()
            # Simple count overlay
            count = predictions[idx].get("count", 0)
            cv2.putText(
                vis_img,
                f"Count: {count}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
            )
            
            # Place in grid
            y_offset = row * max_h
            x_offset = col * max_w
            h, w = vis_img.shape[:2]
            grid[y_offset:y_offset+h, x_offset:x_offset+w] = vis_img
        
        # Save grid
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), grid)
        
        logger.info(f"Grid visualization saved to {output_path}")
