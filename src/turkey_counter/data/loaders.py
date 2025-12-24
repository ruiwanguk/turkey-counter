"""Data loaders for training and inference."""

import logging
from pathlib import Path
from typing import Optional

from torch.utils.data import DataLoader

from turkey_counter.data.dataset import HistoricalTurkeyDataset, TurkeyDataset
from turkey_counter.data.preprocessors import ImagePreprocessor
from turkey_counter.utils.config import Config

logger = logging.getLogger(__name__)


def create_dataloaders(
    data_dir: Path,
    annotations_dir: Path,
    config: Config,
    batch_size: int = 16,
    num_workers: int = 4,
    historical: bool = False,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, validation, and test dataloaders.
    
    Args:
        data_dir: Root directory containing images
        annotations_dir: Directory containing annotation JSON files
        config: Configuration object
        batch_size: Batch size for dataloaders
        num_workers: Number of worker processes
        historical: Whether to use historical dataset with enhancements
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    logger.info("Creating dataloaders")
    
    # Create preprocessor
    preprocessor = ImagePreprocessor(config.preprocessing)
    
    # Select dataset class
    dataset_class = HistoricalTurkeyDataset if historical else TurkeyDataset
    
    # Create datasets
    train_dataset = dataset_class(
        data_dir=data_dir,
        annotations_dir=annotations_dir,
        preprocessor=preprocessor,
        split="train",
    )
    
    val_dataset = dataset_class(
        data_dir=data_dir,
        annotations_dir=annotations_dir,
        preprocessor=preprocessor,
        split="val",
    )
    
    test_dataset = dataset_class(
        data_dir=data_dir,
        annotations_dir=annotations_dir,
        preprocessor=preprocessor,
        split="test",
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    logger.info(
        f"Created dataloaders: train={len(train_dataset)}, "
        f"val={len(val_dataset)}, test={len(test_dataset)}"
    )
    
    return train_loader, val_loader, test_loader
