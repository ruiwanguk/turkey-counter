"""File I/O helper functions."""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def load_image(image_path: Path) -> np.ndarray:
    """Load image from file.
    
    Args:
        image_path: Path to image file
        
    Returns:
        Image as numpy array (BGR format)
    """
    logger.debug(f"Loading image from {image_path}")
    
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    image = cv2.imread(str(image_path))
    
    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")
    
    return image


def save_image(image: np.ndarray, output_path: Path) -> None:
    """Save image to file.
    
    Args:
        image: Image as numpy array (BGR format)
        output_path: Path to save image
    """
    logger.debug(f"Saving image to {output_path}")
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), image)


def load_annotations(annotation_path: Path) -> Dict[str, Any]:
    """Load annotations from JSON file.
    
    Args:
        annotation_path: Path to annotation JSON file
        
    Returns:
        Annotation dictionary
    """
    logger.debug(f"Loading annotations from {annotation_path}")
    
    with open(annotation_path, "r") as f:
        annotations = json.load(f)
    
    return annotations


def save_annotations(annotations: Dict[str, Any], output_path: Path) -> None:
    """Save annotations to JSON file.
    
    Args:
        annotations: Annotation dictionary
        output_path: Path to save annotations
    """
    logger.debug(f"Saving annotations to {output_path}")
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w") as f:
        json.dump(annotations, f, indent=2)


def get_image_paths(directory: Path, extensions: List[str] = None) -> List[Path]:
    """Get all image file paths in directory.
    
    Args:
        directory: Directory to search
        extensions: List of file extensions to include (default: common image formats)
        
    Returns:
        List of image file paths
    """
    if extensions is None:
        extensions = [".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"]
    
    logger.debug(f"Searching for images in {directory}")
    
    image_paths = []
    for ext in extensions:
        image_paths.extend(directory.glob(f"*{ext}"))
        image_paths.extend(directory.glob(f"*{ext.upper()}"))
    
    logger.info(f"Found {len(image_paths)} images in {directory}")
    
    return sorted(image_paths)
