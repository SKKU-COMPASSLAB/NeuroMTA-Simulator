"""Periodic CNN FSD requests shared by the two paper experiments."""

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path


WORKLOADS = ("camera.det", "lane.seg", "driver.monitor")
WORKLOAD_LABELS = ("Camera detection", "Lane detection", "Driver monitoring")
PERIOD_MS = dict(zip(WORKLOADS, (50.0, 40.0, 25.0)))
SLO_MS = dict(PERIOD_MS)
DOMAIN_SIZE_RATIO = (1, 2, 1)
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "default_fsd_config.json"


@dataclass(frozen=True)
class FSDWorkloadConfig:
    """CNN stream settings and domain weights; each camera request batches four images."""

    device_config: str = "medium"
    icnt_flit_size: int | str = "16B"
    ccg_ops_per_seconds: int | float | str = "8GOPS"
    dma_ch_per_instance: int = 1
    camera_image_size: int = 416
    camera_depth: float = 0.33
    camera_width: float = 0.25
    camera_batch_size: int = 4
    camera_num_classes: int = 10
    lane_image_size: tuple[int, int] = (1024, 2048)
    lane_expansion: int = 6
    lane_num_classes: int = 19
    driver_image_size: int = 224
    driver_width: float = 1.0
    driver_num_classes: int = 4
    camera_requests: int = 4
    lane_requests: int = 5
    driver_requests: int = 8
    arrival_mode: str = "periodic"
    domain_size_ratio: tuple[int, ...] = DOMAIN_SIZE_RATIO
    periods_ms: dict[str, float] = field(default_factory=lambda: dict(PERIOD_MS))
    slo_ms: dict[str, float] = field(default_factory=lambda: dict(SLO_MS))

    def __post_init__(self):
        for name in ("camera_image_size", "driver_image_size", "camera_requests", "lane_requests", "driver_requests", "lane_expansion", "camera_num_classes", "lane_num_classes", "driver_num_classes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if self.camera_image_size % 32 or self.driver_image_size % 32:
            raise ValueError("Camera and driver image sizes must be multiples of 32.")
        if self.camera_batch_size != 4:
            raise ValueError("FSD camera requests use batch four.")
        if len(self.lane_image_size) != 2 or any(isinstance(v, bool) or not isinstance(v, int) or v < 192 or v % 32 for v in self.lane_image_size):
            raise ValueError("lane_image_size must contain two multiples of 32 of at least 192.")
        for name in ("camera_depth", "camera_width", "driver_width"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite.")
        if self.arrival_mode not in ("periodic", "simultaneous"):
            raise ValueError("arrival_mode must be periodic or simultaneous.")
        ratios = self.domain_size_ratio
        if not isinstance(ratios, (list, tuple)) or len(ratios) != len(WORKLOADS) or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in ratios):
            raise ValueError("domain_size_ratio must contain one positive integer per FSD workload kind.")
        if sum(ratios) & (sum(ratios) - 1):
            raise ValueError("domain_size_ratio must have a power-of-two sum.")
        for name in ("periods_ms", "slo_ms"):
            values = getattr(self, name)
            if not isinstance(values, dict) or set(values) != set(WORKLOADS) or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in values.values()):
                raise ValueError(f"{name} must contain a positive finite value for every FSD workload kind.")

    def metadata(self):
        return {**asdict(self), "models": {"camera.det": "YOLOXNano", "lane.seg": "FastSCNN", "driver.monitor": "MobileNetV3Small"},
                "camera_batch_size": 4,
                "num_classes": {"camera.det": self.camera_num_classes, "lane.seg": self.lane_num_classes, "driver.monitor": self.driver_num_classes},
                "input_shapes": {"camera.det": (self.camera_batch_size, self.camera_image_size, self.camera_image_size, 3),
                                 "lane.seg": (1, *self.lane_image_size, 3), "driver.monitor": (1, self.driver_image_size, self.driver_image_size, 3)},
                "output_shapes": {"camera.det": tuple((self.camera_batch_size, self.camera_image_size // stride, self.camera_image_size // stride, self.camera_num_classes + 5) for stride in (8, 16, 32)),
                                  "lane.seg": (1, *self.lane_image_size, self.lane_num_classes), "driver.monitor": (1, self.driver_num_classes)},
                "inference": "batch normalization folded into convolutions; dropout disabled",
                "input_residency": "DEVICE_MEMORY", "output_residency": "DEVICE_MEMORY",
                "weights": "independent parameter storage per request",
                "boundary": "raw network outputs; host preprocessing, detection decoding and NMS excluded"}


Config = FSDWorkloadConfig


def build_requests(config):
    """Produce stable IDs and relative response deadlines, including queueing."""
    rows = []
    for domain, (kind, count) in enumerate(zip(WORKLOADS, (config.camera_requests, config.lane_requests, config.driver_requests))):
        for index in range(count):
            rows.append({"workload_id": f"{kind}.{index}", "workload_kind": kind,
                         "arrival_ms": index * config.periods_ms[kind] if config.arrival_mode == "periodic" else 0.0,
                         "slo_ms": config.slo_ms[kind], "domain_index": domain})
    return sorted(rows, key=lambda row: row["arrival_ms"])


def build_workload(kind, config):
    """Emit one network and explicitly store its final output in DRAM."""
    from neuromta.system.software.api import (
        MeshMemoryType, get_global_mesh_device_context, mesh_store, mesh_tensor,
    )
    from neuromta.system.software.nn.fast_scnn import FastSCNN
    from neuromta.system.software.nn.mobilenetv3 import MobileNetV3Small
    from neuromta.system.software.nn.yolox_nano import YOLOXNano

    context = get_global_mesh_device_context()
    if context is None:
        raise RuntimeError("Build FSD workloads inside a MeshDeviceRuntimeContext.")
    if kind == "camera.det":
        model = YOLOXNano(image_size=config.camera_image_size, num_classes=config.camera_num_classes, depth=config.camera_depth, width=config.camera_width)
        shape = (config.camera_batch_size, config.camera_image_size, config.camera_image_size, 3)
    elif kind == "lane.seg":
        model = FastSCNN(image_size=tuple(config.lane_image_size), num_classes=config.lane_num_classes, expansion=config.lane_expansion)
        shape = model.image_shape()
    elif kind == "driver.monitor":
        model = MobileNetV3Small(image_size=config.driver_image_size, num_classes=config.driver_num_classes, width_multiplier=config.driver_width)
        shape = model.image_shape()
    else:
        raise ValueError(f"Unknown FSD workload: {kind}.")
    x = mesh_tensor(*shape, tile_shape=(1, 1) + context.default_tile_shape, preferred_mem=MeshMemoryType.DEVICE_MEMORY)
    outputs = model.forward(x)
    if kind == "camera.det":
        expected = [(config.camera_batch_size, config.camera_image_size // stride, config.camera_image_size // stride, config.camera_num_classes + 5) for stride in (8, 16, 32)]
        if [item.shape for item in outputs] != expected:
            raise RuntimeError("Unexpected camera detection output shapes.")
    else:
        expected = (1, *config.lane_image_size, config.lane_num_classes) if kind == "lane.seg" else (1, config.driver_num_classes)
        if outputs.shape != expected:
            raise RuntimeError(f"Unexpected {kind} output shape: {outputs.shape}.")
        outputs = (outputs,)
    outputs = tuple(mesh_store(item, mesh_tensor(*item.shape, tile_shape=item.tile_shape,
        preferred_mem=MeshMemoryType.DEVICE_MEMORY)) for item in outputs)
    return outputs[0] if kind == "driver.monitor" else outputs
