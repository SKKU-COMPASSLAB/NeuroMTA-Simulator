"""Sweepable hardware parameters and device configs rebuilt with overrides.

A base DeviceConfigType from device_setup_dse is decomposed back into the
keyword arguments of MeshAcceleratorConfig.create, the named overrides are
applied, and the config is rebuilt. Rebuilding (instead of patching fields)
keeps every derived structure consistent: the DMA tile IDs, the NoC core map,
and the memory instances all follow a changed DMA core count.

Add a parameter by adding a Param to PARAMS; every CLI option, plan file, CSV
column, and report label picks it up from there.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable

from neuromta.framework.parser_utils import parse_freq_str, parse_mem_cap_str, parse_ops_str
from neuromta.system.hardware.mesh_accelerator import (
    IP_DRAMSIM_CONFIG_CACHE_FMT, MESH_TILE_COORDS, MeshAcceleratorConfig,
)
from scripts.dse.device_setup_dse import DEVICE_CONFIGS, DeviceConfigType


__all__ = ["Param", "PARAMS", "HW_COLUMNS", "base_kwargs", "build_config", "dma_tile_coords",
           "hardware_values", "parse_value", "format_value", "value_token", "describe_params", "si", "binary_bytes"]


def si(value, unit):
    """Format rates with decimal prefixes (5e9 OPS -> 5 GOPS, 2**30 Hz -> 1.074 GHz)."""
    for prefix, scale in (("T", 1e12), ("G", 1e9), ("M", 1e6), ("K", 1e3)):
        if value >= scale:
            return f"{value / scale:.4g} {prefix}{unit}"
    return f"{value:.4g} {unit}"


def binary_bytes(value):
    """Format capacities with binary prefixes (1048576 -> 1 MiB)."""
    for prefix, scale in (("Gi", 1 << 30), ("Mi", 1 << 20), ("Ki", 1 << 10)):
        if value >= scale:
            return f"{value / scale:g} {prefix}B"
    return f"{value:g} B"


@dataclass(frozen=True)
class Param:
    """One sweepable quantity: how to parse it, show it, apply it, and read it back."""

    column: str                                    # CSV column holding the value actually used
    help: str
    parse: Callable[[Any], float]                  # "8GOPS" / 8e9 -> 8e9
    show: Callable[[float], str]                   # 8e9 -> "8 GOPS"
    apply: Callable[[dict, float], None]           # set it in MeshAcceleratorConfig.create kwargs
    read: Callable[[MeshAcceleratorConfig], float]  # read it from a built config
    example: str
    token: Callable[[float], str] = lambda v: f"{v:g}"  # 8e9 -> "8GOPS", accepted back by parse

    @property
    def label(self):
        return self.help.split(" (")[0]


def _numeric(parser, integer=False):
    def parse(value):
        number = parser(value) if isinstance(value, str) else value
        if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number) \
                or number <= 0:
            raise ValueError(f"expected a positive value, got {value!r}")
        if integer:
            if float(number) != int(number):
                raise ValueError(f"expected an integer, got {value!r}")
            return int(number)
        return number
    return parse


def _set(key):
    def apply(kwargs, value):
        kwargs[key] = value
    return apply


def _round_half_up(value):
    return math.floor(value + 0.5)


def dma_tile_coords(mesh_shape, n_cores):
    """DMA tiles on the two edge columns of the NoC mesh, spread over the rows.

    For mesh (x, y) and N cores: MESH_TILE_COORDS((x, y), stride=(round((x-1)/(N/2-1)), y-1)),
    i.e. columns 0 and y-1, rows evenly spaced from 0. N=2 (zero denominator)
    places one row: (0, 0) and (0, y-1). A count the formula cannot produce
    exactly (e.g. N=6 on x=4 rounds to 4 tiles) is rejected.
    """
    x, y = mesh_shape
    if isinstance(n_cores, bool) or not isinstance(n_cores, int) or n_cores < 2:
        raise ValueError(f"dma_cores must be an integer >= 2, got {n_cores!r}.")
    if y < 2:
        raise ValueError(f"dma_cores needs at least two NoC columns, mesh is {x}x{y}.")
    row_stride = x if n_cores == 2 else _round_half_up((x - 1) / (n_cores / 2 - 1))
    coords = MESH_TILE_COORDS((x, y), offset=(0, 0), stride=(max(row_stride, 1), y - 1))
    if len(coords) != n_cores:
        possible = sorted({2, *(n for n in range(4, 2 * x + 1, 2)
                                if len(MESH_TILE_COORDS((x, y), stride=(
                                    max(_round_half_up((x - 1) / (n / 2 - 1)), 1), y - 1))) == n)})
        raise ValueError(f"dma_cores={n_cores} on a {x}x{y} NoC mesh places {len(coords)} tiles; "
                         f"supported counts are {possible}.")
    return coords


def _set_dma_cores(kwargs, value):
    kwargs["dma_tile_coords"] = dma_tile_coords(kwargs["icnt_mesh_shape"], value)


PARAMS: dict[str, Param] = {
    "ccg_ops": Param(
        "ccg_ops_per_second", "Compute rate of one CCG (ccg_ops_per_seconds)",
        _numeric(parse_ops_str), lambda v: si(v, "OPS"), _set("ccg_ops_per_seconds"),
        lambda c: c["ccg_config"].ops_per_seconds, "8GOPS", lambda v: si(v, "OPS").replace(" ", "")),
    "flit": Param(
        "noc_flit_bytes", "NoC flit size (icnt_flit_size)",
        _numeric(parse_mem_cap_str), lambda v: f"{v:g} B", _set("icnt_flit_size"),
        lambda c: c["icnt_config"].flit_size, "16B", lambda v: f"{int(v)}B"),
    "dma_ch": Param(
        "dma_ch_per_instance", "Memory channels per DMA core (dma_ch_per_instance)",
        _numeric(float, integer=True), lambda v: f"{v:g} ch", _set("dma_ch_per_instance"),
        lambda c: c["mem_config"].n_channel_per_instance, "4"),
    "dma_cores": Param(
        "dma_cores", "DMA core count N (dma_tile_coords on the two edge columns)",
        _numeric(float, integer=True), lambda v: f"{v:g} DMA", _set_dma_cores,
        lambda c: len(c["global_config"].dma_tile_ids), "8"),
    "clock": Param(
        "clock_hz", "Processor clock (processor_clock_freq)",
        _numeric(parse_freq_str), lambda v: si(v, "Hz"), _set("processor_clock_freq"),
        lambda c: c["global_config"].processor_clock_freq, "1GHz", lambda v: f"{int(v)}Hz"),
    "local_cache": Param(
        "ccg_local_cache_bytes", "CCG local cache size (ccg_local_cache)",
        _numeric(parse_mem_cap_str), binary_bytes, _set("ccg_local_cache"),
        lambda c: c["ccg_config"].local_cache, "1MB", lambda v: f"{int(v)}B"),
}
HW_COLUMNS = tuple(p.column for p in PARAMS.values())
# dma_cores re-derives coordinates from the mesh shape, so apply it last.
_APPLY_ORDER = tuple(sorted(PARAMS, key=lambda name: name == "dma_cores"))


def parse_value(name, value):
    """Parse one parameter value ('8GOPS', '16B', 4, ...) into its numeric form."""
    if name not in PARAMS:
        raise ValueError(f"Unknown hardware parameter {name!r}; choose from {', '.join(PARAMS)}.")
    try:
        return PARAMS[name].parse(value)
    except Exception as error:  # the neuromta parsers raise bare Exception
        raise ValueError(f"{name}: invalid value {value!r} (example {PARAMS[name].example}): {error}") from None


def format_value(name, value):
    return PARAMS[name].show(float(value))


def value_token(name, value):
    """Compact form for point names, --fix, and plan files ('8GOPS', '16B', '4')."""
    return PARAMS[name].token(float(value))


def base_kwargs(device):
    """MeshAcceleratorConfig.create arguments that reproduce a registered base device."""
    config = DEVICE_CONFIGS[DeviceConfigType(device)]
    system, noc, ccg, memory = (config[key] for key in ("global_config", "icnt_config", "ccg_config", "mem_config"))
    coords = noc._core_id_to_coord_map
    return dict(
        processor_clock_freq=system.processor_clock_freq,
        icnt_mesh_shape=tuple(noc.shape), icnt_flit_size=noc.flit_size,
        icnt_max_payload_size=noc.max_payload_size, icnt_subnets=noc.subnets,
        booksim2_enable=noc.booksim2_enable,
        ccg_tile_coords=[coords[i] for i in system.ccg_tile_ids], ccg_ops_per_seconds=ccg.ops_per_seconds,
        ccg_x_dim=ccg.tile_x_dim, ccg_y_dim=ccg.tile_y_dim, ccg_local_cache=ccg.local_cache,
        ccg_ld_buffer_size=ccg.ld_buffer_size, ccg_st_buffer_size=ccg.st_buffer_size,
        dma_tile_coords=[coords[i] for i in system.dma_tile_ids],
        dma_ch_per_instance=memory.n_channel_per_instance, dma_channel_size=memory.channel_size,
        dma_mem_config_path=memory.dramsim3_src_config_path,
        dma_mem_config_cache_fmt=IP_DRAMSIM_CONFIG_CACHE_FMT, dramsim3_enable=memory.dramsim3_enable)


def build_config(device, overrides=None):
    """Rebuild a base device with {param: value} overrides; the registry is untouched."""
    kwargs = base_kwargs(device)
    overrides = dict(overrides or {})
    for name in _APPLY_ORDER:
        if name in overrides:
            PARAMS[name].apply(kwargs, parse_value(name, overrides[name]))
    unknown = set(overrides) - set(PARAMS)
    if unknown:
        raise ValueError(f"Unknown hardware parameter(s) {sorted(unknown)}; choose from {', '.join(PARAMS)}.")
    rows, cols = kwargs["icnt_mesh_shape"]
    ccg, dma = (set(map(tuple, kwargs[key])) for key in ("ccg_tile_coords", "dma_tile_coords"))
    outside = sorted(c for c in ccg | dma if not (0 <= c[0] < rows and 0 <= c[1] < cols))
    if outside:
        raise ValueError(f"{device}: tiles {outside} lie outside the {rows}x{cols} NoC mesh.")
    if ccg & dma:
        raise ValueError(f"{device}: tiles {sorted(ccg & dma)} are assigned to both a CCG and a DMA core.")
    return MeshAcceleratorConfig.create(config_name=f"dse_{device}", **kwargs)


def hardware_values(config):
    """{CSV column: value} of every parameter as built."""
    return {param.column: param.read(config) for param in PARAMS.values()}


def describe_params(devices=()):
    """Plain-text parameter table, plus each base device's current values."""
    lines = ["Hardware parameters (use as NAME in --sweep/--fix and plan files):"]
    lines.extend(f"  {name:<12} {param.help}; e.g. {param.example}" for name, param in PARAMS.items())
    for device in devices:
        values = hardware_values(build_config(device))
        mesh = "x".join(map(str, base_kwargs(device)["icnt_mesh_shape"]))
        lines.append(f"Base {device} (NoC {mesh}): " + ", ".join(
            f"{name}={format_value(name, values[param.column])}" for name, param in PARAMS.items()))
    return "\n".join(lines)
