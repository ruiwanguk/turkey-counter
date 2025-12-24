"""Data augmentation transforms."""

import logging
import random
from typing import Tuple

import cv2
import numpy as np

from turkey_counter.utils.config import AugmentationConfig

logger = logging.getLogger(__name__)


class ImageAugmentor:
    """Image augmentation pipeline for training.
    
    Args:
        config: Augmentation configuration
    """
    
    def __init__(self, config: AugmentationConfig):
        self.config = config
    
    def __call__(self, image: np.ndarray) -> np.ndarray:
        """Apply random augmentations to image.
        
        Args:
            image: Input image (preprocessed)
            
        Returns:
            Augmented image
        """
        # Horizontal flip
        if self.config.horizontal_flip and random.random() > 0.5:
            image = cv2.flip(image, 1)
        
        # Vertical flip
        if self.config.vertical_flip and random.random() > 0.5:
            image = cv2.flip(image, 0)
        
        # Rotation
        if self.config.rotation_range > 0:
            angle = random.uniform(-self.config.rotation_range, self.config.rotation_range)
            image = self._rotate(image, angle)
        
        # Brightness adjustment
        if self.config.brightness_range != (1.0, 1.0):
            factor = random.uniform(*self.config.brightness_range)
            image = np.clip(image * factor, 0, 1)
        
        # Zoom
        if self.config.zoom_range != (1.0, 1.0):
            factor = random.uniform(*self.config.zoom_range)
            image = self._zoom(image, factor)
        
        return image
    
    def _rotate(self, image: np.ndarray, angle: float) -> np.ndarray:
        """Rotate image by given angle.
        
        Args:
            image: Input image
            angle: Rotation angle in degrees
            
        Returns:
            Rotated image
        """
        height, width = image.shape[:2]
        center = (width // 2, height // 2)
        
        # Get rotation matrix
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        # Perform rotation
        rotated = cv2.warpAffine(
            image, matrix, (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )
        
        return rotated
    
    def _zoom(self, image: np.ndarray, factor: float) -> np.ndarray:
        """Zoom image by given factor.
        
        Args:
            image: Input image
            factor: Zoom factor (>1 = zoom in, <1 = zoom out)
            
        Returns:
            Zoomed image
        """
        height, width = image.shape[:2]
        
        # Calculate new dimensions
        new_height = int(height / factor)
        new_width = int(width / factor)
        
        # Crop or pad to maintain size
        if factor > 1.0:
            # Zoom in - crop center
            y_start = (height - new_height) // 2
            x_start = (width - new_width) // 2
            cropped = image[y_start:y_start+new_height, x_start:x_start+new_width]
            zoomed = cv2.resize(cropped, (width, height), interpolation=cv2.INTER_LINEAR)
        else:
            # Zoom out - resize and pad
            resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
            zoomed = np.zeros_like(image)
            y_offset = (height - new_height) // 2
            x_offset = (width - new_width) // 2
            zoomed[y_offset:y_offset+new_height, x_offset:x_offset+new_width] = resized
        
        return zoomed
