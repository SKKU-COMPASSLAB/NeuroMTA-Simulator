import enum
from copy import deepcopy
import math

from neuromta.framework.parser_utils import parse_mem_cap_str, parse_ops_str, parse_freq_str
from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig, MESH_TILE_COORDS


class DeviceConfigType(enum.Enum):
    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"
    
    
_DEVICE_ARGUMENTS = {
    DeviceConfigType.SMALL: dict(
        processor_clock_freq=parse_freq_str("500MHz"),
        
        icnt_mesh_shape=(5, 5),
        icnt_flit_size=parse_mem_cap_str("16B"),
        
        ccg_ops_per_seconds=parse_ops_str("32GOPS"),
        ccg_tile_coords=MESH_TILE_COORDS((4, 3), offset=(0, 1)),
        
        dma_tile_coords=[(0, 3), (1, 0), (3, 4), (4, 1)],
        dma_ch_per_instance=1,
        dma_mem_config_path="LPDDR4_8Gb_x16_2400",
    ),
    
    DeviceConfigType.MEDIUM: dict(
        processor_clock_freq=parse_freq_str("500MHz"),

        icnt_mesh_shape=(10, 10),
        icnt_flit_size=parse_mem_cap_str("32B"),
        
        ccg_ops_per_seconds=parse_ops_str("32GOPS"),
        ccg_tile_coords=MESH_TILE_COORDS((8, 8), offset=(1, 1)),
        ccg_local_cache=parse_mem_cap_str("1MB"),
        ccg_ld_buffer_size=parse_mem_cap_str("128KB"),
        ccg_st_buffer_size=parse_mem_cap_str("128KB"),
        
        dma_tile_coords=MESH_TILE_COORDS((8, 10), offset=(1, 0), stride=(4, 9)) + MESH_TILE_COORDS((10, 8), offset=(0, 1), stride=(9, 4)),
        dma_ch_per_instance=1,
        dma_mem_config_path="LPDDR4_8Gb_x16_2400",
    ),
    
    DeviceConfigType.LARGE: dict(
        processor_clock_freq=parse_freq_str("1GHz"),
        
        icnt_mesh_shape=(10, 18),
        icnt_flit_size=parse_mem_cap_str("16B"),
        
        ccg_ops_per_seconds=parse_ops_str("1TOPS"),
        ccg_tile_coords=MESH_TILE_COORDS((8, 16), offset=(1, 1)),
        
        dma_tile_coords=MESH_TILE_COORDS((8, 18), offset=(1, 0), stride=(4, 17)) + MESH_TILE_COORDS((10, 16), offset=(0, 1), stride=(9, 8)),
        dma_ch_per_instance=1,
        dma_mem_config_path="HBM2_8Gb_x128",
    ),
}

_DEVICE_FACTORIES = {DeviceConfigType.SMALL: MeshAcceleratorConfig.small,
                     DeviceConfigType.MEDIUM: MeshAcceleratorConfig.medium,
                     DeviceConfigType.LARGE: MeshAcceleratorConfig.large}
DEVICE_CONFIGS = {kind: _DEVICE_FACTORIES[kind](**arguments) for kind, arguments in _DEVICE_ARGUMENTS.items()}


def workload_device_options(config):
    """Parse workload JSON hardware fields into validated create_device arguments."""
    if not isinstance(config.device_config, str):
        raise ValueError("device_config must name a hardware preset: small, medium or large.")
    preset = DeviceConfigType(config.device_config.strip().lower())
    flit_size = config.icnt_flit_size
    if isinstance(flit_size, str):
        try:
            flit_size = parse_mem_cap_str(flit_size.strip())
        except Exception as error:
            raise ValueError(f"Invalid icnt_flit_size: {config.icnt_flit_size}.") from error
    if isinstance(flit_size, bool) or not isinstance(flit_size, int) or flit_size <= 0:
        raise ValueError("icnt_flit_size must be a positive integer byte count or memory size string.")
    ops = config.ccg_ops_per_seconds
    if isinstance(ops, str):
        ops = parse_ops_str(ops)
    if isinstance(ops, bool) or not isinstance(ops, (int, float)) or not math.isfinite(ops) or ops <= 0:
        raise ValueError("ccg_ops_per_seconds must be positive and finite, or an operations/second string.")
    channels = config.dma_ch_per_instance
    if isinstance(channels, bool) or not isinstance(channels, int) or channels <= 0:
        raise ValueError("dma_ch_per_instance must be a positive integer.")
    speedups = {}
    for name in ("icnt_channel_speedup", "icnt_injection_speedup", "icnt_egress_speedup"):
        value = getattr(config, name, 1)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer (flits/cycle).")
        speedups[name] = value
    return {"device_config_type": preset, "icnt_flit_size": flit_size,
            "ccg_ops_per_seconds": ops, "dma_ch_per_instance": channels, **speedups}


def create_device(
    device_config_type: DeviceConfigType=DeviceConfigType.LARGE,
    icnt_flit_size: int | None = None,
    ccg_ops_per_seconds: int | float | None = None,
    ccg_tile_coords: list[tuple[int, int]] | None = None,
    dma_tile_coords: list[tuple[int, int]] | None = None,
    dma_ch_per_instance: int | None = None,
    dma_mem_config_path: str | None = None,
    icnt_channel_speedup: int | None = None,
    icnt_injection_speedup: int | None = None,
    icnt_egress_speedup: int | None = None,
):
    if isinstance(device_config_type, str):
        device_config_type = DeviceConfigType(device_config_type)
    
    if device_config_type not in DEVICE_CONFIGS:
        raise ValueError(f"Invalid device config type: {device_config_type}")
    overrides = {"icnt_flit_size": icnt_flit_size, "ccg_ops_per_seconds": ccg_ops_per_seconds,
                 "ccg_tile_coords": ccg_tile_coords, "dma_tile_coords": dma_tile_coords,
                 "dma_ch_per_instance": dma_ch_per_instance, "dma_mem_config_path": dma_mem_config_path,
                 "icnt_channel_speedup": icnt_channel_speedup,
                 "icnt_injection_speedup": icnt_injection_speedup,
                 "icnt_egress_speedup": icnt_egress_speedup}
    overrides = {name: value for name, value in overrides.items() if value is not None}
    if overrides:
        # Rebuild component configs so topology and DRAM bandwidth agree with overrides.
        arguments = {**_DEVICE_ARGUMENTS[device_config_type], **overrides}
        config = _DEVICE_FACTORIES[device_config_type](**arguments)
    else:
        config = deepcopy(DEVICE_CONFIGS[device_config_type])
    return MeshAccelerator(**config)



if __name__ == "__main__":
    device = create_device(DeviceConfigType.LARGE)
    device = create_device(DeviceConfigType.MEDIUM)
    device = create_device(DeviceConfigType.SMALL)
