import enum

from neuromta.framework.parser_utils import parse_mem_cap_str, parse_ops_str
from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig, MESH_TILE_COORDS


class DeviceConfigType(enum.Enum):
    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"
    SWEEP_1 = "sweep_1"
    SWEEP_2 = "sweep_2"
    
    
DEVICE_CONFIGS: dict[DeviceConfigType, MeshAcceleratorConfig] = {
    DeviceConfigType.SMALL: MeshAcceleratorConfig.small(
        icnt_mesh_shape=(4, 4),
        ccg_ops_per_seconds=parse_ops_str("1GOPS"),
        ccg_tile_coords=MESH_TILE_COORDS((4, 3), offset=(0, 1)),
        dma_tile_coords=[(0, 0), (1, 0), (2, 0), (3, 0)],
    ),
    
    DeviceConfigType.MEDIUM: MeshAcceleratorConfig.medium(
        icnt_mesh_shape=(8, 10),
        icnt_flit_size=parse_mem_cap_str("16B"),
        
        ccg_ops_per_seconds=parse_ops_str("5GOPS"),
        ccg_tile_coords=MESH_TILE_COORDS((8, 8), offset=(0, 1)),
        
        dma_tile_coords=MESH_TILE_COORDS((8, 10), offset=(0, 0), stride=(4, 9)),
        dma_ch_per_instance=1,
        dma_mem_config_path="LPDDR4_8Gb_x16_2400",
    ),
    
    DeviceConfigType.LARGE: MeshAcceleratorConfig.large(
        icnt_mesh_shape=(8, 18),
        ccg_ops_per_seconds=parse_ops_str("1TOPS"),
        ccg_tile_coords=MESH_TILE_COORDS((8, 17), offset=(0, 1)),
        dma_tile_coords=MESH_TILE_COORDS((8, 18), offset=(0, 0), stride=(2, 17)),
    ),

    DeviceConfigType.SWEEP_1: MeshAcceleratorConfig.medium(
            icnt_mesh_shape=(4, 6),
            icnt_flit_size=parse_mem_cap_str("32B"),
            
            ccg_ops_per_seconds=parse_ops_str("4GOPS"),
            ccg_tile_coords=MESH_TILE_COORDS((4, 4), offset=(0, 1)),
            
            dma_tile_coords=MESH_TILE_COORDS((4, 6), offset=(0, 0), stride=(1, 5)),
            dma_ch_per_instance=16,
            dma_mem_config_path="LPDDR4_8Gb_x16_2400",
    ),
    DeviceConfigType.SWEEP_2: MeshAcceleratorConfig.medium(
                icnt_mesh_shape=(8, 10),
                icnt_flit_size=parse_mem_cap_str("32B"),
                
                ccg_ops_per_seconds=parse_ops_str("8GOPS"),
                ccg_tile_coords=MESH_TILE_COORDS((8, 8), offset=(0, 1)),
                
                dma_tile_coords=MESH_TILE_COORDS((8, 10), offset=(0, 0), stride=(1, 9)),
                dma_ch_per_instance=16,
                dma_mem_config_path="LPDDR4_8Gb_x16_2400",
    ),
}


def create_device(device_config_type: str=DeviceConfigType.LARGE):
    config = DEVICE_CONFIGS.get(device_config_type, None)
    if config is None:
        raise ValueError(f"Invalid device config type: {device_config_type}")
    
    return MeshAccelerator(**config)


if __name__ == "__main__":
    device = create_device(DeviceConfigType.LARGE)
    device = create_device(DeviceConfigType.MEDIUM)
    device = create_device(DeviceConfigType.SMALL)