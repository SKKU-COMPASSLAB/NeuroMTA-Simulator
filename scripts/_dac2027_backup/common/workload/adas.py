"""Single-shot ADAS with object detection, road segmentation and driver monitoring."""

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path


WORKLOADS = ("object.det", "road.seg", "driver.monitor")
WORKLOAD_LABELS = ("Object detection", "Road-scene segmentation", "Driver monitoring")
SLO_MS = dict(zip(WORKLOADS, (33.33, 33.33, 25.0)))
DOMAIN_SIZE_RATIO = (1, 2, 1)
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "default_adas_config.json"


@dataclass(frozen=True)
class ADASWorkloadConfig:
    """CNN stream settings and domain weights; each object detection request batches four images."""

    device_config: str = "medium"
    icnt_flit_size: int | str = "16B"
    icnt_channel_speedup: int = 1
    icnt_injection_speedup: int = 1
    icnt_egress_speedup: int = 1
    ccg_ops_per_seconds: int | float | str = "8GOPS"
    dma_ch_per_instance: int = 1
    object_image_size: int = 416
    object_depth: float = 0.33
    object_width: float = 0.25
    object_batch_size: int = 4
    object_num_classes: int = 10
    road_image_size: tuple[int, int] = (1024, 2048)
    road_expansion: int = 6
    road_num_classes: int = 19
    driver_image_size: int = 224
    driver_width: float = 1.0
    driver_num_classes: int = 4
    domain_size_ratio: tuple[int, ...] = DOMAIN_SIZE_RATIO
    slo_ms: dict[str, float] | None = field(default_factory=lambda: dict(SLO_MS))

    def __post_init__(self):
        for name in ("object_image_size", "driver_image_size", "road_expansion", "object_num_classes", "road_num_classes", "driver_num_classes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if self.object_image_size % 32 or self.driver_image_size % 32:
            raise ValueError("Object and driver image sizes must be multiples of 32.")
        if self.object_batch_size != 4:
            raise ValueError("ADAS object detection requests use batch four.")
        if len(self.road_image_size) != 2 or any(isinstance(v, bool) or not isinstance(v, int) or v < 192 or v % 32 for v in self.road_image_size):
            raise ValueError("road_image_size must contain two multiples of 32 of at least 192.")
        for name in ("object_depth", "object_width", "driver_width"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite.")
        ratios = self.domain_size_ratio
        if not isinstance(ratios, (list, tuple)) or len(ratios) != len(WORKLOADS) or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in ratios):
            raise ValueError("domain_size_ratio must contain one positive integer per ADAS workload kind.")
        if sum(ratios) & (sum(ratios) - 1):
            raise ValueError("domain_size_ratio must have a power-of-two sum.")
        if self.slo_ms is not None:
            values = self.slo_ms
            if not isinstance(values, dict) or set(values) != set(WORKLOADS) or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in values.values()):
                raise ValueError("slo_ms must be None or contain a positive finite budget for every workload kind.")

    def metadata(self):
        return {**asdict(self), "models": {"object.det": "YOLOXNano", "road.seg": "FastSCNN", "driver.monitor": "MobileNetV3Small"},
                "num_classes": {"object.det": self.object_num_classes, "road.seg": self.road_num_classes, "driver.monitor": self.driver_num_classes},
                "input_shapes": {"object.det": (self.object_batch_size, self.object_image_size, self.object_image_size, 3),
                                 "road.seg": (1, *self.road_image_size, 3), "driver.monitor": (1, self.driver_image_size, self.driver_image_size, 3)},
                "output_shapes": {"object.det": tuple((self.object_batch_size, self.object_image_size // stride, self.object_image_size // stride, self.object_num_classes + 5) for stride in (8, 16, 32)),
                                  "road.seg": (1, *self.road_image_size, self.road_num_classes), "driver.monitor": (1, self.driver_num_classes)},
                "inference": "batch normalization folded into convolutions; dropout disabled",
                "input_residency": "DEVICE_MEMORY", "output_residency": "DEVICE_MEMORY",
                "weights": "independent parameter storage per request",
                "boundary": "raw network outputs; host preprocessing, detection decoding and NMS excluded"}


Config = ADASWorkloadConfig


def build_requests(config):
    """Submit each compiled workload once, at timestamp zero."""
    return [{"workload_id": f"{kind}.0", "workload_kind": kind, "arrival_ms": 0.,
             "domain_index": index,
             **({"slo_ms": config.slo_ms[kind]} if config.slo_ms is not None else {})}
            for index, kind in enumerate(WORKLOADS)]


def build_workload(kind, config):
    """Emit one network with its final outputs stored in DRAM."""
    from neuromta.system.software.api import (
        MeshMemoryType, get_global_mesh_device_context, mesh_store, mesh_tensor,
    )
    from neuromta.system.software.nn.fast_scnn import FastSCNN
    from neuromta.system.software.nn.mobilenetv3 import MobileNetV3Small
    from neuromta.system.software.nn.yolox_nano import YOLOXNano

    context = get_global_mesh_device_context()
    if context is None:
        raise RuntimeError("Build ADAS workloads inside a MeshDeviceRuntimeContext.")
    if kind == "object.det":
        model = YOLOXNano(image_size=config.object_image_size, num_classes=config.object_num_classes, depth=config.object_depth, width=config.object_width)
        shape = (config.object_batch_size, config.object_image_size, config.object_image_size, 3)
    elif kind == "road.seg":
        model = FastSCNN(image_size=tuple(config.road_image_size), num_classes=config.road_num_classes, expansion=config.road_expansion)
        shape = model.image_shape()
    elif kind == "driver.monitor":
        model = MobileNetV3Small(image_size=config.driver_image_size, num_classes=config.driver_num_classes, width_multiplier=config.driver_width)
        shape = model.image_shape()
    else:
        raise ValueError(f"Unknown ADAS workload: {kind}.")
    x = mesh_tensor(*shape, tile_shape=(1, 1) + context.default_tile_shape, preferred_mem=MeshMemoryType.DEVICE_MEMORY)
    outputs = model.forward(x)
    if kind == "object.det":
        expected = [(config.object_batch_size, config.object_image_size // stride, config.object_image_size // stride, config.object_num_classes + 5) for stride in (8, 16, 32)]
        if [item.shape for item in outputs] != expected:
            raise RuntimeError("Unexpected object detection output shapes.")
    else:
        expected = (1, *config.road_image_size, config.road_num_classes) if kind == "road.seg" else (1, config.driver_num_classes)
        if outputs.shape != expected:
            raise RuntimeError(f"Unexpected {kind} output shape: {outputs.shape}.")
        outputs = (outputs,)
    if kind == "road.seg":
        # The final interpolation writes directly to DRAM without another copy.
        return tuple(item.to_device_memory() for item in outputs)
    outputs = tuple(mesh_store(item, mesh_tensor(*item.shape, tile_shape=item.tile_shape,
        preferred_mem=MeshMemoryType.DEVICE_MEMORY)) for item in outputs)
    return outputs[0] if kind == "driver.monitor" else outputs
