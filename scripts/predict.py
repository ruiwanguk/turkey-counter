#!/usr/bin/env python3
"""Prediction script for turkey counter models."""

import argparse
import json
import logging
from pathlib import Path

from turkey_counter.inference.predictor import TurkeyPredictor
from turkey_counter.inference.postprocess import aggregate_counts
from turkey_counter.utils.logging import setup_logging


def main():
    parser = argparse.ArgumentParser(description="Run turkey counter predictions")
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Path to trained model",
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to image or directory of images",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Path to save results (JSON format)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.5,
        help="Confidence threshold",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Save visualization images",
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
    
    # Create predictor
    predictor = TurkeyPredictor(args.model)
    
    # Run predictions
    if args.input.is_file():
        # Single image
        result = predictor.predict_single(
            args.input,
            confidence_threshold=args.confidence,
            visualize=args.visualize,
        )
        print(f"\nDetected {result['count']} turkeys in {args.input.name}")
        
        if args.output:
            with open(args.output, "w") as f:
                json.dump(result, f, indent=2)
    
    elif args.input.is_dir():
        # Batch prediction
        results = predictor.predict_batch(
            args.input,
            confidence_threshold=args.confidence,
            visualize=args.visualize,
        )
        
        # Print summary
        stats = aggregate_counts(results)
        print(f"\nProcessed {stats['total_images']} images")
        print(f"Total turkeys detected: {stats['total_turkeys']}")
        print(f"Average per image: {stats['mean_count']:.2f}")
        print(f"Range: {stats['min_count']} - {stats['max_count']}")
        
        if args.output:
            output_data = {
                "results": results,
                "statistics": stats,
            }
            with open(args.output, "w") as f:
                json.dump(output_data, f, indent=2)
    
    else:
        print(f"Error: {args.input} is not a valid file or directory")


if __name__ == "__main__":
    main()
