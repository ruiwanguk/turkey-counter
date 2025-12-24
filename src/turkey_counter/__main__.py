"""CLI entry point for the turkey counter application."""

import argparse
import logging
from pathlib import Path
from typing import Optional

from turkey_counter.inference.predictor import TurkeyPredictor
from turkey_counter.utils.config import load_config

logger = logging.getLogger(__name__)


def main() -> None:
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Turkey Counter - Count turkeys in images"
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Train command
    train_parser = subparsers.add_parser("train", help="Train a model")
    train_parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to training configuration file",
    )
    train_parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Path to data directory",
    )
    train_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("models/checkpoints"),
        help="Path to save model checkpoints",
    )
    
    # Predict command
    predict_parser = subparsers.add_parser("predict", help="Run inference on images")
    predict_parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to image file or directory",
    )
    predict_parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Path to trained model",
    )
    predict_parser.add_argument(
        "--config",
        type=Path,
        help="Path to inference configuration file",
    )
    predict_parser.add_argument(
        "--output",
        type=Path,
        help="Path to save results (default: stdout)",
    )
    predict_parser.add_argument(
        "--visualize",
        action="store_true",
        help="Save visualization images",
    )
    
    # Evaluate command
    eval_parser = subparsers.add_parser("evaluate", help="Evaluate a model")
    eval_parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Path to trained model",
    )
    eval_parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Path to evaluation data directory",
    )
    eval_parser.add_argument(
        "--config",
        type=Path,
        help="Path to evaluation configuration file",
    )
    eval_parser.add_argument(
        "--output",
        type=Path,
        help="Path to save evaluation report",
    )
    
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        return
    
    if args.command == "train":
        from turkey_counter.training.trainer import train_model
        
        logger.info(f"Loading training configuration from {args.config}")
        config = load_config(args.config)
        
        logger.info(f"Starting training with data from {args.data_dir}")
        train_model(config, args.data_dir, args.output_dir)
        
    elif args.command == "predict":
        logger.info(f"Loading model from {args.model}")
        predictor = TurkeyPredictor(args.model, args.config)
        
        if args.input.is_file():
            logger.info(f"Running inference on single image: {args.input}")
            result = predictor.predict_single(args.input, visualize=args.visualize)
            print(f"Detected {result['count']} turkeys in {args.input}")
        elif args.input.is_dir():
            logger.info(f"Running batch inference on directory: {args.input}")
            results = predictor.predict_batch(args.input, visualize=args.visualize)
            for img_path, result in results.items():
                print(f"{img_path}: {result['count']} turkeys")
        else:
            logger.error(f"Input path does not exist: {args.input}")
            
    elif args.command == "evaluate":
        from turkey_counter.evaluation.metrics import evaluate_model
        
        logger.info(f"Evaluating model from {args.model}")
        config = load_config(args.config) if args.config else None
        metrics = evaluate_model(args.model, args.data_dir, config)
        
        print("\nEvaluation Results:")
        print(f"  MAE:  {metrics['mae']:.2f}")
        print(f"  RMSE: {metrics['rmse']:.2f}")
        print(f"  R²:   {metrics['r2']:.4f}")


if __name__ == "__main__":
    main()
