"""Model training orchestration."""

import logging
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from turkey_counter.models.base import BaseModel
from turkey_counter.training.callbacks import EarlyStopping, ModelCheckpoint
from turkey_counter.training.metrics import MetricsTracker
from turkey_counter.utils.config import Config

logger = logging.getLogger(__name__)


class Trainer:
    """Training orchestrator for turkey counting models.
    
    Args:
        model: Model to train
        train_loader: Training data loader
        val_loader: Validation data loader
        config: Training configuration
        device: Device to train on ('cuda' or 'cpu')
    """
    
    def __init__(
        self,
        model: BaseModel,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: Config,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config.training
        self.device = device
        
        # Setup optimizer
        self.optimizer = self._create_optimizer()
        
        # Setup learning rate scheduler
        self.scheduler = self._create_scheduler()
        
        # Setup callbacks
        self.early_stopping = EarlyStopping(
            patience=self.config.early_stopping_patience
        )
        self.checkpoint = ModelCheckpoint(
            save_best_only=self.config.save_best_only
        )
        
        # Metrics tracker
        self.metrics = MetricsTracker()
        
        logger.info(f"Trainer initialized on device: {device}")
    
    def _create_optimizer(self) -> torch.optim.Optimizer:
        """Create optimizer based on config."""
        optimizer_name = self.config.optimizer.lower()
        lr = self.config.learning_rate
        weight_decay = self.config.weight_decay
        
        if optimizer_name == "adam":
            optimizer = torch.optim.Adam(
                self.model.parameters(), lr=lr, weight_decay=weight_decay
            )
        elif optimizer_name == "sgd":
            optimizer = torch.optim.SGD(
                self.model.parameters(), lr=lr, weight_decay=weight_decay, momentum=0.9
            )
        elif optimizer_name == "adamw":
            optimizer = torch.optim.AdamW(
                self.model.parameters(), lr=lr, weight_decay=weight_decay
            )
        else:
            raise ValueError(f"Unsupported optimizer: {optimizer_name}")
        
        return optimizer
    
    def _create_scheduler(self) -> Optional[torch.optim.lr_scheduler._LRScheduler]:
        """Create learning rate scheduler based on config."""
        scheduler_name = self.config.lr_scheduler.lower()
        
        if scheduler_name == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=self.config.num_epochs
            )
        elif scheduler_name == "step":
            scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer, step_size=30, gamma=0.1
            )
        elif scheduler_name == "plateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode="min", patience=5
            )
        else:
            scheduler = None
        
        return scheduler
    
    def train_epoch(self) -> float:
        """Train for one epoch.
        
        Returns:
            Average training loss
        """
        self.model.train()
        total_loss = 0.0
        
        progress_bar = tqdm(self.train_loader, desc="Training")
        
        for batch_idx, (images, targets) in enumerate(progress_bar):
            # Move to device
            images = images.to(self.device)
            targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]
            
            # Forward pass
            self.optimizer.zero_grad()
            predictions = self.model(images)
            
            # Compute loss
            loss = self.model.compute_loss(predictions, targets)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Update metrics
            total_loss += loss.item()
            
            # Update progress bar
            progress_bar.set_postfix(loss=loss.item())
        
        avg_loss = total_loss / len(self.train_loader)
        return avg_loss
    
    def validate(self) -> float:
        """Validate on validation set.
        
        Returns:
            Average validation loss
        """
        self.model.eval()
        total_loss = 0.0
        
        with torch.no_grad():
            for images, targets in tqdm(self.val_loader, desc="Validation"):
                # Move to device
                images = images.to(self.device)
                targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]
                
                # Forward pass
                predictions = self.model(images)
                
                # Compute loss
                loss = self.model.compute_loss(predictions, targets)
                
                total_loss += loss.item()
        
        avg_loss = total_loss / len(self.val_loader)
        return avg_loss
    
    def train(self, output_dir: Path) -> None:
        """Run full training loop.
        
        Args:
            output_dir: Directory to save checkpoints
        """
        logger.info(f"Starting training for {self.config.num_epochs} epochs")
        
        for epoch in range(self.config.num_epochs):
            logger.info(f"\nEpoch {epoch + 1}/{self.config.num_epochs}")
            
            # Train
            train_loss = self.train_epoch()
            logger.info(f"Train loss: {train_loss:.4f}")
            
            # Validate
            val_loss = self.validate()
            logger.info(f"Val loss: {val_loss:.4f}")
            
            # Update learning rate
            if self.scheduler:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()
            
            # Save checkpoint
            self.checkpoint.step(self.model, val_loss, output_dir / f"epoch_{epoch+1}.pt")
            
            # Early stopping check
            if self.early_stopping.step(val_loss):
                logger.info(f"Early stopping triggered at epoch {epoch + 1}")
                break
        
        logger.info("Training completed")


def train_model(config: Config, data_dir: Path, output_dir: Path) -> None:
    """High-level training function.
    
    Args:
        config: Configuration object
        data_dir: Data directory
        output_dir: Output directory for checkpoints
    """
    from turkey_counter.data.loaders import create_dataloaders
    from turkey_counter.models.detector import TurkeyDetector
    
    # Create data loaders
    train_loader, val_loader, _ = create_dataloaders(
        data_dir=data_dir,
        annotations_dir=data_dir.parent / "annotations",
        config=config,
        batch_size=config.training.batch_size,
    )
    
    # Create model
    model = TurkeyDetector(config.model.model_dump())
    
    # Create trainer
    trainer = Trainer(model, train_loader, val_loader, config)
    
    # Train
    trainer.train(output_dir)
