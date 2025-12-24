"""Configuration management using Pydantic."""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml
from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger(__name__)


class PreprocessingConfig(BaseModel):
    """Image preprocessing configuration."""
    
    image_size: tuple[int, int] = Field(default=(640, 640))
    normalize_mean: tuple[float, float, float] = Field(default=(0.485, 0.456, 0.406))
    normalize_std: tuple[float, float, float] = Field(default=(0.229, 0.224, 0.225))
    enhance_contrast: bool = Field(default=False)
    denoise: bool = Field(default=False)
    
    @field_validator("image_size")
    @classmethod
    def validate_image_size(cls, v: tuple[int, int]) -> tuple[int, int]:
        """Validate image size is positive."""
        if v[0] <= 0 or v[1] <= 0:
            raise ValueError("Image dimensions must be positive")
        return v


class AugmentationConfig(BaseModel):
    """Data augmentation configuration."""
    
    horizontal_flip: bool = Field(default=True)
    vertical_flip: bool = Field(default=False)
    rotation_range: int = Field(default=15)
    brightness_range: tuple[float, float] = Field(default=(0.8, 1.2))
    zoom_range: tuple[float, float] = Field(default=(0.9, 1.1))


class ModelConfig(BaseModel):
    """Model architecture configuration."""
    
    architecture: str = Field(default="yolov8")
    backbone: str = Field(default="resnet50")
    pretrained: bool = Field(default=True)
    num_classes: int = Field(default=1)
    confidence_threshold: float = Field(default=0.5)
    nms_threshold: float = Field(default=0.4)


class TrainingConfig(BaseModel):
    """Training configuration."""
    
    batch_size: int = Field(default=16)
    num_epochs: int = Field(default=100)
    learning_rate: float = Field(default=0.001)
    optimizer: str = Field(default="adam")
    weight_decay: float = Field(default=0.0001)
    lr_scheduler: str = Field(default="cosine")
    early_stopping_patience: int = Field(default=10)
    save_best_only: bool = Field(default=True)


class Config(BaseModel):
    """Main configuration class."""
    
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    augmentation: AugmentationConfig = Field(default_factory=AugmentationConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)


def load_config(config_path: Path) -> Config:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration YAML file
        
    Returns:
        Configuration object
    """
    logger.info(f"Loading configuration from {config_path}")
    
    with open(config_path, "r") as f:
        config_dict = yaml.safe_load(f)
    
    config = Config(**config_dict)
    logger.debug(f"Configuration loaded: {config}")
    
    return config


def save_config(config: Config, config_path: Path) -> None:
    """Save configuration to YAML file.
    
    Args:
        config: Configuration object
        config_path: Path to save configuration YAML file
    """
    logger.info(f"Saving configuration to {config_path}")
    
    config_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(config_path, "w") as f:
        yaml.dump(config.model_dump(), f, default_flow_style=False)
