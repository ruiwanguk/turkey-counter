"""Generate evaluation reports."""

import logging
from pathlib import Path
from typing import Dict

logger = logging.getLogger(__name__)


def generate_report(
    metrics: Dict[str, float],
    output_path: Path,
    format: str = "markdown",
) -> None:
    """Generate evaluation report.
    
    Args:
        metrics: Evaluation metrics dictionary
        output_path: Path to save report
        format: Report format ('markdown' or 'html')
    """
    if format == "markdown":
        content = _generate_markdown_report(metrics)
    elif format == "html":
        content = _generate_html_report(metrics)
    else:
        raise ValueError(f"Unsupported format: {format}")
    
    # Save report
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write(content)
    
    logger.info(f"Report saved to {output_path}")


def _generate_markdown_report(metrics: Dict[str, float]) -> str:
    """Generate markdown report."""
    report = "# Turkey Counter Evaluation Report\n\n"
    report += "## Metrics\n\n"
    report += "| Metric | Value |\n"
    report += "|--------|-------|\n"
    
    for name, value in metrics.items():
        report += f"| {name} | {value:.4f} |\n"
    
    return report


def _generate_html_report(metrics: Dict[str, float]) -> str:
    """Generate HTML report."""
    report = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Turkey Counter Evaluation Report</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 20px; }
            table { border-collapse: collapse; width: 100%; }
            th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }
            th { background-color: #4CAF50; color: white; }
        </style>
    </head>
    <body>
        <h1>Turkey Counter Evaluation Report</h1>
        <h2>Metrics</h2>
        <table>
            <tr><th>Metric</th><th>Value</th></tr>
    """
    
    for name, value in metrics.items():
        report += f"<tr><td>{name}</td><td>{value:.4f}</td></tr>\n"
    
    report += """
        </table>
    </body>
    </html>
    """
    
    return report
