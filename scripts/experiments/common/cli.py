"""Command-line options shared by finite scheduling experiments."""

import os
from pathlib import Path

from .runtime_setup import SCHEDULERS


def add_common_arguments(parser, default_output_dir, *, schedulers=SCHEDULERS):
    """Keep execution and export flags consistent across experiment scripts."""
    parser.add_argument("-o", "--output-dir", type=Path, default=default_output_dir)
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--skip-main", action="store_true")
    parser.add_argument("--save-timeseries", action="store_true")
    parser.add_argument("--max-parallel", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--schedulers", nargs="+", choices=schedulers, default=schedulers)
    parser.add_argument("--window-cycles", type=int, default=100_000)


def validate_common_arguments(parser, args):
    """Reject invalid process/export settings before spawning workers."""
    if args.max_parallel < 1 or args.window_cycles < 1:
        parser.error("--max-parallel and --window-cycles must be positive.")
    if len(set(args.schedulers)) != len(args.schedulers):
        parser.error("Duplicate schedulers would overwrite the same output directory.")
