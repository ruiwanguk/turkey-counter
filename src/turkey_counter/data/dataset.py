"""PyTorch Dataset classes for turkey images."""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from turkey_counter.data.preprocessors import ImagePreprocessor
from turkey_counter.utils.io import load_annotations, load_image

logger = logging.getLogger(__name__)


class TurkeyDataset(Dataset):
    """Dataset for turkey detection and counting.
    
    Args:
        data_dir: Root directory containing images
        annotations_dir: Directory containing annotation JSON files
        preprocessor: Image preprocessing pipeline
        split: Dataset split ('train', 'val', or 'test')
        transform: Optional additional transformations
    """
    
    def __init__(
        self,
        data_dir: Path,
        annotations_dir: Path,
        preprocessor: ImagePreprocessor,
        split: str = "train",
        transform: Optional[Any] = None,
    ):
        self.data_dir = Path(data_dir)
        self.annotations_dir = Path(annotations_dir)
        self.preprocessor = preprocessor
        self.split = split
        self.transform = transform
        
        # Load image paths and annotations
        self.samples = self._load_samples()
        
        logger.info(
            f"Loaded {len(self.samples)} samples for split '{split}'"
        )
    
    def _load_samples(self) -> List[Dict[str, Any]]:
        """Load all samples with their annotations.
        
        Returns:
            List of sample dictionaries containing image path and annotations
        """
        samples = []
        
        # Look for annotation files
        annotation_files = list(self.annotations_dir.glob(f"{self.split}/*.json"))
        
        for ann_file in annotation_files:
            annotations = load_annotations(ann_file)
            
            # Get corresponding image path
            image_name = annotations.get("image_name")
            if not image_name:
                logger.warning(f"No image_name in {ann_file}, skipping")
                continue
            
            image_path = self.data_dir / image_name
            if not image_path.exists():
                logger.warning(f"Image not found: {image_path}, skipping")
                continue
            
            samples.append({
                "image_path": image_path,
                "annotations": annotations,
            })
        
        return samples
    
    def __len__(self) -> int:
        """Return dataset size."""
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Get a single sample.
        
        Args:
            idx: Sample index
            
        Returns:
            Tuple of (preprocessed_image_tensor, target_dict)
        """
        sample = self.samples[idx]
        
        # Load image
        image = load_image(sample["image_path"])
        
        # Preprocess
        image = self.preprocessor.preprocess(image)
        
        # Apply additional transforms if provided
        if self.transform:
            image = self.transform(image)
        
        # Convert to tensor
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).float()
        
        # Prepare target
        annotations = sample["annotations"]
        target = {
            "count": annotations.get("count", 0),
            "boxes": torch.tensor(
                annotations.get("boxes", []), dtype=torch.float32
            ),
            "labels": torch.tensor(
                annotations.get("labels", []), dtype=torch.int64
            ),
        }
        
        return image_tensor, target


class HistoricalTurkeyDataset(TurkeyDataset):
    """Dataset specialized for historical low-quality turkey images.
    
    Applies additional preprocessing for degraded images from early 20th century.
    """
    
    def __init__(
        self,
        data_dir: Path,
        annotations_dir: Path,
        preprocessor: ImagePreprocessor,
        split: str = "train",
        transform: Optional[Any] = None,
        enhance_contrast: bool = True,
        denoise: bool = True,
    ):
        self.enhance_contrast = enhance_contrast
        self.denoise = denoise
        
        super().__init__(data_dir, annotations_dir, preprocessor, split, transform)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Get a single sample with historical image enhancements.
        
        Args:
            idx: Sample index
            
        Returns:
            Tuple of (preprocessed_image_tensor, target_dict)
        """
        sample = self.samples[idx]
        
        # Load image
        image = load_image(sample["image_path"])
        
        # Apply historical image enhancements
        if self.denoise:
            image = cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)
        
        if self.enhance_contrast:
            # Convert to LAB color space
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            
            # Apply CLAHE to L channel
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            l = clahe.apply(l)
            
            # Merge and convert back
            lab = cv2.merge([l, a, b])
            image = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        # Preprocess
        image = self.preprocessor.preprocess(image)
        
        # Apply additional transforms if provided
        if self.transform:
            image = self.transform(image)
        
        # Convert to tensor
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).float()
        
        # Prepare target
        annotations = sample["annotations"]
        target = {
            "count": annotations.get("count", 0),
            "boxes": torch.tensor(
                annotations.get("boxes", []), dtype=torch.float32
            ),
            "labels": torch.tensor(
                annotations.get("labels", []), dtype=torch.int64
            ),
        }
        
        return image_tensor, target
