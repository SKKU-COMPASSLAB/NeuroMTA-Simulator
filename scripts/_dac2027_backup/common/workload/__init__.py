"""Workload registry shared by execution and saved-profile visualization.

Each module provides Config, DEFAULT_CONFIG_PATH, WORKLOADS, WORKLOAD_LABELS,
build_requests(config), and build_workload(kind, config). Config is a dataclass
with hardware settings, domain_size_ratio and metadata(); workload-specific
validation stays there.
Stateful scenarios additionally provide create_workload_builder(config), which
returns a worker-local builder with the same (kind, config) signature. Requests
may include dependent_workload_ids for persistent stream ordering.
DOMAIN_IDS optionally names shared virtual partitions separately from task kinds;
each request's domain_index selects one of those partitions.
"""

import importlib
import json
from pathlib import Path

WORKLOAD_MODULES = {"adas": ".adas", "vr": ".vr", "ar": ".ar"}


def get_workload(name):
    """Select a workload without importing its defaults into the experiment driver."""
    if name not in WORKLOAD_MODULES:
        raise ValueError(f"Unknown workload: {name}.")
    return importlib.import_module(WORKLOAD_MODULES[name], __name__)


def config_from_dict(name, values):
    """Reconstruct a validated configuration from JSON or a saved manifest."""
    if not isinstance(values, dict):
        raise ValueError("Workload configuration must be a JSON object.")
    from ..device_setup import workload_device_options
    try:
        config = get_workload(name).Config(**values)
        workload_device_options(config)
        return config
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid {name} workload configuration: {error}") from error


def load_workload_config(name, path=None):
    """Read one settings snapshot before launching isolated simulations."""
    path = Path(path or get_workload(name).DEFAULT_CONFIG_PATH).expanduser().resolve()
    try:
        values = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read workload configuration {path}: {error}") from error
    return config_from_dict(name, values), path
