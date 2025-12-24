#!/usr/bin/env python3
"""Training script for turkey counter models."""

import argparse
import logging
from pathlib import Path

from turkey_counter.training.trainer import train_model
from turkey_counter.utils.config import load_config
from turkey_counter.utils.logging import setup_logging


def main():
    parser = argparse.ArgumentParser(description="Train turkey counter model")
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to configuration file",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Path to training data directory",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("models/checkpoints"),
        help="Path to save checkpoints",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(level=args.log_level)
    
    # Load config
    config = load_config(args.config)
    
    # Train model
    train_model(config, args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
