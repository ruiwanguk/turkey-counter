#!/usr/bin/env python3
"""Export model to different formats (ONNX, TorchScript, etc.)."""

import argparse
import logging
from pathlib import Path

import torch

from turkey_counter.models.detector import TurkeyDetector
from turkey_counter.utils.logging import setup_logging


def export_to_onnx(model: torch.nn.Module, output_path: Path, input_size: tuple = (1, 3, 640, 640)):
    """Export model to ONNX format.
    
    Args:
        model: PyTorch model
        output_path: Path to save ONNX model
        input_size: Input tensor size (B, C, H, W)
    """
    dummy_input = torch.randn(input_size)
    
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"},
        },
    )
    
    logging.info(f"Model exported to ONNX: {output_path}")


def export_to_torchscript(model: torch.nn.Module, output_path: Path):
    """Export model to TorchScript format.
    
    Args:
        model: PyTorch model
        output_path: Path to save TorchScript model
    """
    scripted_model = torch.jit.script(model)
    scripted_model.save(str(output_path))
    
    logging.info(f"Model exported to TorchScript: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Export model to different formats")
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Path to trained model",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output path for exported model",
    )
    parser.add_argument(
        "--format",
        default="onnx",
        choices=["onnx", "torchscript"],
        help="Export format",
    )
    parser.add_argument(
        "--input-size",
        nargs=4,
        type=int,
        default=[1, 3, 640, 640],
        help="Input size (B C H W)",
    )
    
    args = parser.parse_args()
    
    setup_logging()
    
    # Load model
    checkpoint = torch.load(args.model, map_location="cpu")
    model = TurkeyDetector(checkpoint["config"])
    model.load(args.model)
    model.eval()
    
    # Export
    if args.format == "onnx":
        export_to_onnx(model, args.output, tuple(args.input_size))
    elif args.format == "torchscript":
        export_to_torchscript(model, args.output)


if __name__ == "__main__":
    main()
