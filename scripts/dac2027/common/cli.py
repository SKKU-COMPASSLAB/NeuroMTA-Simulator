"""Separate command lines for profiling and saved-result visualization."""

import argparse
import math
from pathlib import Path

from .registry import SCENARIOS, VARIANTS

MAX_PARALLEL_DEFAULT = 32
CACHE_DIR = Path(__file__).resolve().parents[1] / ".cache"


def _excluded(values, allowed, option):
    values = (values,) if isinstance(values, str) else values
    names = {name.lower() for value in values for name in value.replace(",", " ").split()}
    if names - set(allowed):
        raise ValueError(f"Unknown {option}: {', '.join(sorted(names - set(allowed)))}.")
    return names


def profile_options(args=None):
    """Validate options before reading configs or allocating output."""
    options = {"output_dir": None, "disable_scenario": (), "disable_scheduler": (),
               "max_parallel": None, "no_parallel": False, "no_process_limit": False,
               "workload_config": None, "save_timeseries": False, "window_cycles": 100000,
               "starvation_cycles": 200000, "candidate_window": 16, "spatial_locality_weight": 1.0,
               "spatial_resize_threshold": 0.1,
               "prefetch_cache_reserve_ratio": 0.25,
               **{f"workload_{name}_config": None for name in SCENARIOS}, **(args or {})}
    excluded_scenarios = _excluded(options["disable_scenario"], SCENARIOS, "scenario")
    excluded_schedulers = _excluded(options["disable_scheduler"], VARIANTS, "scheduler")
    options["scenarios"] = tuple(name for name in SCENARIOS if name not in excluded_scenarios)
    options["schedulers"] = tuple(name for name in VARIANTS if name not in excluded_schedulers)
    if not options["scenarios"] or not options["schedulers"]:
        raise ValueError("At least one scenario and scheduler must remain enabled.")
    name = options["output_dir"]
    if name is not None and (not isinstance(name, str) or name in ("", ".", "..") or "/" in name or "\\" in name or Path(name).is_absolute()):
        raise ValueError("output_dir must be a single directory name below scripts/dac2027/.cache.")
    modes = int(options["max_parallel"] is not None) + int(options["no_parallel"]) + int(options["no_process_limit"])
    if modes > 1:
        raise ValueError("Choose only one of max_parallel, no_parallel and no_process_limit.")
    if options["max_parallel"] is not None and (isinstance(options["max_parallel"], bool) or not isinstance(options["max_parallel"], int) or options["max_parallel"] < 1):
        raise ValueError("max_parallel must be a positive integer.")
    for name in ("window_cycles", "starvation_cycles", "candidate_window"):
        if isinstance(options[name], bool) or not isinstance(options[name], int) or options[name] < 1:
            raise ValueError(f"{name} must be a positive integer.")
    weight = options["spatial_locality_weight"]
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight < 0:
        raise ValueError("spatial_locality_weight must be a finite nonnegative number.")
    threshold = options["spatial_resize_threshold"]
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError("spatial_resize_threshold must be a finite number in (0, 1].")
    reserve = options["prefetch_cache_reserve_ratio"]
    if isinstance(reserve, bool) or not isinstance(reserve, (int, float)) or not math.isfinite(reserve) or not 0 <= reserve <= 1:
        raise ValueError("prefetch_cache_reserve_ratio must be a finite number in [0, 1].")
    if options["workload_config"] is not None:
        if len(options["scenarios"]) != 1:
            raise ValueError("Use scenario-specific config options when multiple scenarios are enabled.")
        key = f"workload_{options['scenarios'][0]}_config"
        if options[key] is not None:
            raise ValueError("Duplicate config paths for the enabled scenario.")
        options[key] = options["workload_config"]
        options["workload_config"] = None
    return options


def _profile_parser(description="Profile the DAC 2027 single-shot scenarios."):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("-o", "--output-dir", help="Directory name below scripts/dac2027/.cache (default: profile_[index]).")
    parser.add_argument("--disable-scenario", nargs="+", action="extend", default=[])
    parser.add_argument("--disable-scheduler", nargs="+", action="extend", default=[])
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--max-parallel", type=int, help="Maximum concurrent processes (default: 32).")
    modes.add_argument("--no-parallel", action="store_true")
    modes.add_argument("--no-process-limit", action="store_true")
    for name in SCENARIOS:
        parser.add_argument(f"--workload-{name}-config", type=Path)
    parser.add_argument("--workload-config", type=Path, help="Config path when exactly one scenario is enabled.")
    parser.add_argument("--save-timeseries", action="store_true")
    parser.add_argument("--prefetch-cache-reserve-ratio", type=float, default=0.25,
                        help="Fraction of each CCG's cache remaining after LD/ST allocation protected from tensor placement for prefetch, for every scheduler (default: 0.25; range: [0, 1]).")
    parser.add_argument("--spatial-locality-weight", type=float, default=1.0,
                        help="Input-bank distance weight for Spatial + Pressure and RESPAS only; forced to 0 for Spatial and Spatial + Resize (default: 1; 0 disables locality).")
    parser.add_argument("--spatial-resize-threshold", "--resize-threshold", type=float, default=0.1,
                        help="Minimum retained fraction of compiler-preferred CCG area when resizing is enabled; ignored when disabled (default: 0.1; range: (0, 1]).")
    for name, value in (("window-cycles", 100000), ("starvation-cycles", 200000), ("candidate-window", 16)):
        parser.add_argument(f"--{name}", type=int, default=value)
    return parser


def parse_profile_arguments(argv=None):
    parser = _profile_parser()
    try:
        return profile_options(vars(parser.parse_args(argv)))
    except ValueError as error:
        parser.error(str(error))


def parse_visualize_arguments(argv=None):
    parser = argparse.ArgumentParser(description="Draw DAC response-time and resource-utilization figures from saved profiles.")
    parser.add_argument("-p", "--profile-dir", type=Path, required=True,
                        help="Profile directory path, or a directory name below scripts/dac2027/.cache.")
    return vars(parser.parse_args(argv))


def slo_options(args=None):
    """Validate the common options and the request-generation interval."""
    options = profile_options(args)
    duration = options.get("duration_ms")
    if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration) or duration <= 0:
        raise ValueError("duration_ms must be positive and finite.")
    return options


def parse_slo_arguments(argv=None):
    parser = _profile_parser("Profile periodic requests with deadline termination.")
    parser.add_argument("--duration-ms", type=float, required=True, help="Request-generation interval in ms; each workload emits floor(duration/period) requests.")
    try:
        return slo_options(vars(parser.parse_args(argv)))
    except ValueError as error:
        parser.error(str(error))
