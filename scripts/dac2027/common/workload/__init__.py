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
import math
from decimal import Decimal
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


def validate_periods(periods, kinds):
    """Validate optional periodic settings independently of response budgets."""
    if periods is not None and (not isinstance(periods, dict) or set(periods) != set(kinds) or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in periods.values())):
        raise ValueError("period_ms must contain a positive finite period for every workload kind.")


def build_periodic_requests(name, config, duration_ms):
    """Emit floor(duration/period) serialized requests per workload, starting at 0."""
    if isinstance(duration_ms, bool) or not isinstance(duration_ms, (int, float)) or not math.isfinite(duration_ms) or duration_ms <= 0:
        raise ValueError("duration_ms must be positive and finite.")
    module = get_workload(name)
    validate_periods(config.period_ms, module.WORKLOADS)
    if config.period_ms is None or config.slo_ms is None:
        raise ValueError("Periodic SLO experiments require period_ms and slo_ms in the workload config.")
    requests = []
    for order, template in enumerate(module.build_requests(config)):
        kind = template["workload_kind"]
        period = Decimal(str(config.period_ms[kind]))
        count = int(Decimal(str(duration_ms)) // period)
        for index in range(count):
            requests.append({**template, "workload_id": f"{kind}.{index}", "request_index": index,
                             "arrival_ms": float(index * period), "period_ms": float(period),
                             "slo_ms": config.slo_ms[kind],
                             "dependent_workload_ids": (f"{kind}.{index - 1}",) if index else (),
                             "_order": order})
    requests.sort(key=lambda r: (r["arrival_ms"], r["_order"], r["request_index"]))
    for request in requests:
        request.pop("_order")
    return requests
