#!/usr/bin/env python3
"""Evaluation script for turkey counter models."""

import argparse
import json
import logging
from pathlib import Path

from turkey_counter.evaluation.metrics import evaluate_model
from turkey_counter.evaluation.reports import generate_report
from turkey_counter.utils.logging import setup_logging


def main():
    parser = argparse.ArgumentParser(description="Evaluate turkey counter model")
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Path to trained model",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Path to evaluation data directory",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Path to save evaluation report",
    )
    parser.add_argument(
        "--format",
        default="markdown",
        choices=["markdown", "html", "json"],
        help="Output format",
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
    
    # Evaluate model
    metrics = evaluate_model(args.model, args.data_dir)
    
    # Print metrics
    print("\nEvaluation Results:")
    print("=" * 50)
    for name, value in metrics.items():
        print(f"{name:25s}: {value:.4f}")
    print("=" * 50)
    
    # Save report if requested
    if args.output:
        if args.format == "json":
            with open(args.output, "w") as f:
                json.dump(metrics, f, indent=2)
        else:
            generate_report(metrics, args.output, format=args.format)
        print(f"\nReport saved to {args.output}")


if __name__ == "__main__":
    main()
