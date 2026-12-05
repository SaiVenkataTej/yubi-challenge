"""Command-line entry point for the batch bond pricing engine."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import sys

from bondengine.batch import BatchSummary, process_file

DEFAULT_OUTPUT_PATH = Path("out/results.csv")
DEFAULT_ERRORS_PATH = Path("out/errors.csv")


def build_parser() -> argparse.ArgumentParser:
    """Construct CLI argument parser for bondengine; e.g. parser = build_parser()."""
    parser = argparse.ArgumentParser(
        prog="python -m bondengine.cli",
        description="Batch bond pricing, yield solving, and risk engine.",
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to input CSV file.",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_PATH,
        type=Path,
        help=f"Path to priced results CSV file (default: {DEFAULT_OUTPUT_PATH}).",
    )
    parser.add_argument(
        "--errors",
        default=DEFAULT_ERRORS_PATH,
        type=Path,
        help=f"Path to error log CSV file (default: {DEFAULT_ERRORS_PATH}).",
    )
    parser.add_argument(
        "--workers",
        default=1,
        type=int,
        help="Number of worker processes for batch valuation (default: 1).",
    )
    return parser


def format_summary(summary: BatchSummary) -> str:
    """Format a human-readable execution summary string; e.g. print(format_summary(summary))."""
    return "\n".join(
        (
            f"Rows read:   {summary.total_rows}",
            f"Priced:      {summary.priced_count}",
            f"Errors:      {summary.error_count}",
            f"Elapsed:     {summary.elapsed_seconds:.4f}s",
            f"Throughput:  {summary.bonds_per_second:.2f} bonds/sec",
            f"Results CSV: {summary.output_path}",
            f"Errors CSV:  {summary.errors_path}",
        )
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments, run batch valuation, and print summary; e.g. main(['--input', 'data/sample_bonds.csv'])."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        summary = process_file(
            input_path=args.input,
            output_path=args.output,
            errors_path=args.errors,
            workers=args.workers,
        )
    except (FileNotFoundError, ValueError, TypeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(format_summary(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
