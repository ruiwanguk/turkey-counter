"""Image preprocessing pipeline."""

import logging
from typing import Tuple

import cv2
import numpy as np

from turkey_counter.utils.config import PreprocessingConfig

logger = logging.getLogger(__name__)


class ImagePreprocessor:
    """Image preprocessing pipeline.
    
    Args:
        config: Preprocessing configuration
    """
    
    def __init__(self, config: PreprocessingConfig):
        self.config = config
        self.target_size = config.image_size
        self.normalize_mean = np.array(config.normalize_mean, dtype=np.float32)
        self.normalize_std = np.array(config.normalize_std, dtype=np.float32)
    
    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """Apply preprocessing pipeline to image.
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            Preprocessed image
        """
        # Resize
        image = self._resize(image)
        
        # Convert to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Convert to float32 and normalize to [0, 1]
        image = image.astype(np.float32) / 255.0
        
        # Normalize with ImageNet statistics (or custom)
        image = (image - self.normalize_mean) / self.normalize_std
        
        return image
    
    def _resize(self, image: np.ndarray) -> np.ndarray:
        """Resize image to target size.
        
        Args:
            image: Input image
            
        Returns:
            Resized image
        """
        height, width = image.shape[:2]
        target_h, target_w = self.target_size
        
        # Calculate aspect ratio preserving dimensions
        aspect_ratio = width / height
        target_aspect = target_w / target_h
        
        if aspect_ratio > target_aspect:
            # Width is limiting factor
            new_width = target_w
            new_height = int(target_w / aspect_ratio)
        else:
            # Height is limiting factor
            new_height = target_h
            new_width = int(target_h * aspect_ratio)
        
        # Resize
        resized = cv2.resize(
            image, (new_width, new_height), interpolation=cv2.INTER_LINEAR
        )
        
        # Pad to target size
        padded = np.zeros((target_h, target_w, 3), dtype=image.dtype)
        y_offset = (target_h - new_height) // 2
        x_offset = (target_w - new_width) // 2
        padded[y_offset:y_offset+new_height, x_offset:x_offset+new_width] = resized
        
        return padded
    
    def denormalize(self, image: np.ndarray) -> np.ndarray:
        """Reverse normalization for visualization.
        
        Args:
            image: Normalized image
            
        Returns:
            Denormalized image in [0, 255] uint8 range
        """
        # Reverse normalization
        image = (image * self.normalize_std) + self.normalize_mean
        
        # Clip to [0, 1] and convert to uint8
        image = np.clip(image * 255.0, 0, 255).astype(np.uint8)
        
        return image
