"""Inference graphs and model configurations shared by scheduling experiments."""

from dataclasses import asdict, dataclass
import math

from neuromta.system.software.api import (
    MeshMemoryType, get_global_mesh_device_context, mesh_conv2d, mesh_linear,
    mesh_max_pool2d, mesh_parameter, mesh_relu, mesh_store, mesh_tensor,
)


WORKLOAD_KINDS = ("compute_intensive", "memory_intensive")
WORKLOAD_PAIRS = {
    "compute_compute": ("compute_intensive", "compute_intensive"),
    "memory_memory": ("memory_intensive", "memory_intensive"),
    "compute_memory": ("compute_intensive", "memory_intensive"),
}

CAMERAS = ("front", "left", "right", "rear")
FSD_WORKLOADS = ("camera.det", "lane.seg", "driver.monitor")
FSD_SLO_MS = dict(zip(FSD_WORKLOADS, (50.0, 40.0, 25.0)))
FSD_PERIOD_MS = dict(zip(FSD_WORKLOADS, (50.0, 40.0, 25.0)))
# E3 Virtual domains follow FSD_WORKLOADS: camera, lane, driver. Give lane
# half the mesh; power-of-two rectangles match the compiler's sizing choices.
FSD_DOMAIN_SIZE_RATIO = (1, 2, 1)


@dataclass(frozen=True)
class FSDWorkloadConfig:
    """Shared FSD setup; E3 selects batch four, independent-camera runs use one."""

    camera_image_size: int = 416
    camera_depth: float = 0.33
    camera_width: float = 0.25
    lane_image_size: tuple[int, int] = (512, 1024)
    lane_expansion: int = 6
    driver_image_size: int = 224
    driver_width: float = 1.0
    camera_requests: int = 4
    lane_requests: int = 5
    driver_requests: int = 8
    arrival_mode: str = "periodic"
    camera_batch_size: int = 1

    def __post_init__(self):
        VisionWorkloadConfig(self.camera_image_size, 10, self.camera_depth, self.camera_width)
        if isinstance(self.camera_batch_size, bool) or not isinstance(self.camera_batch_size, int) or self.camera_batch_size not in (1, len(CAMERAS)):
            raise ValueError("camera_batch_size must be 1 (independent) or 4 (batched cameras).")
        for name in ("lane_expansion", "driver_image_size", "camera_requests", "lane_requests", "driver_requests"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        lane_shape = tuple(self.lane_image_size)
        if len(lane_shape) != 2 or any(isinstance(v, bool) or not isinstance(v, int)
                                       or v < 192 or v % 32 for v in lane_shape):
            raise ValueError("lane_image_size must contain two multiples of 32 of at least 192.")
        object.__setattr__(self, "lane_image_size", lane_shape)
        if self.driver_image_size % 32:
            raise ValueError("driver_image_size must be divisible by 32.")
        if isinstance(self.driver_width, bool) or not isinstance(self.driver_width, (int, float)) or not math.isfinite(self.driver_width) or self.driver_width <= 0:
            raise ValueError("driver_width must be positive and finite.")
        if self.arrival_mode not in ("periodic", "simultaneous"):
            raise ValueError("arrival_mode must be periodic or simultaneous.")

    def metadata(self):
        """Record the graph boundary and all release/model choices."""
        return {**asdict(self),
                "camera_batch": ("one batch-four camera workload per release" if self.camera_batch_size == 4
                                 else "four independent batch-one camera workloads per release"),
                "camera_order": CAMERAS,
                "camera_input_shape": (self.camera_batch_size, self.camera_image_size, self.camera_image_size, 3),
                "periods_ms": FSD_PERIOD_MS if self.arrival_mode == "periodic" else None,
                "models": {"camera.det": "YOLOXNano", "lane.seg": "FastSCNN",
                           "driver.monitor": "MobileNetV3Small"},
                "num_classes": {"camera.det": 10, "lane.seg": 19, "driver.monitor": 4},
                "input_residency": "device_memory", "output_residency": "device_memory",
                "independent_weights_per_workload": True,
                "postprocessing": "raw model outputs; decoding, NMS and host processing excluded"}


def build_fsd_requests(config: FSDWorkloadConfig):
    """Build stable request IDs, arrival times, response budgets, and domain indices."""
    requests = []
    counts = (config.camera_requests, config.lane_requests, config.driver_requests)
    for domain_index, (kind, count) in enumerate(zip(FSD_WORKLOADS, counts)):
        for release in range(count):
            arrival = release * FSD_PERIOD_MS[kind] if config.arrival_mode == "periodic" else 0.0
            cameras = CAMERAS if kind == "camera.det" and config.camera_batch_size == 1 else (None,)
            for camera in cameras:
                workload_id = f"{kind}.{camera}.{release}" if camera is not None else f"{kind}.{release}"
                requests.append({"workload_id": workload_id, "workload_kind": kind,
                                 "arrival_ms": arrival, "slo_ms": FSD_SLO_MS[kind],
                                 "domain_index": domain_index})
    return sorted(requests, key=lambda request: request["arrival_ms"])


def build_fsd_workload(kind: str, config: FSDWorkloadConfig):
    """Emit one detector, segmenter, or driver classifier and store its outputs."""
    if kind == "camera.det":
        return build_vision_workload(VisionWorkloadConfig(
            config.camera_image_size, 10, config.camera_depth, config.camera_width,
            batch_size=config.camera_batch_size))
    from neuromta.system.software.nn.fast_scnn import FastSCNN
    from neuromta.system.software.nn.mobilenetv3 import MobileNetV3Small

    context = get_global_mesh_device_context()
    if context is None:
        raise RuntimeError("Build a workload inside a MeshDeviceRuntimeContext.")
    if kind == "lane.seg":
        model = FastSCNN(image_size=config.lane_image_size, num_classes=19, expansion=config.lane_expansion)
        expected_shape = (1, *config.lane_image_size, 19)
    elif kind == "driver.monitor":
        model = MobileNetV3Small(image_size=config.driver_image_size, num_classes=4,
                                 width_multiplier=config.driver_width)
        expected_shape = (1, 4)
    else:
        raise ValueError(f"Unknown FSD workload kind: {kind}.")
    x = mesh_tensor(*model.image_shape(), tile_shape=(1, 1) + context.default_tile_shape,
                    preferred_mem=MeshMemoryType.DEVICE_MEMORY)
    output = model.forward(x)
    if output.shape != expected_shape:
        raise RuntimeError(f"Unexpected {kind} output shape: {output.shape}.")
    return mesh_store(output, mesh_tensor(*output.shape, tile_shape=output.tile_shape,
                                         preferred_mem=MeshMemoryType.DEVICE_MEMORY))


@dataclass(frozen=True)
class VisionWorkloadConfig:
    """Shared detector setup: E2 uses batch one, E3 batches all four cameras."""

    image_size: int = 416
    num_classes: int = 10
    depth: float = 0.33
    width: float = 0.25
    batch_size: int = 1

    def __post_init__(self):
        for name in ("image_size", "num_classes", "batch_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if self.image_size % 32:
            raise ValueError("image_size must be divisible by 32 for YOLOXNano.")
        for name in ("depth", "width"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite.")

    def metadata(self):
        """Record model dimensions and the simulated inference boundary."""
        return {**asdict(self), "model": "YOLOXNano",
                "input_shape": (self.batch_size, self.image_size, self.image_size, 3),
                "output_shapes": self.output_shapes,
                "independent_weights_per_workload": True,
                "input_residency": "device_memory", "output_residency": "device_memory",
                "postprocessing": "raw detection heads; decoding and NMS excluded"}

    @property
    def output_shapes(self):
        return tuple((self.batch_size, self.image_size // stride, self.image_size // stride, self.num_classes + 5)
                     for stride in (8, 16, 32))


def build_vision_workload(config: VisionWorkloadConfig | None = None):
    """Emit one batched detector graph and store all three raw detection heads."""
    from neuromta.system.software.nn.yolox_nano import YOLOXNano

    config = VisionWorkloadConfig() if config is None else config
    context = get_global_mesh_device_context()
    if context is None:
        raise RuntimeError("Build a workload inside a MeshDeviceRuntimeContext.")
    detector = YOLOXNano(image_size=config.image_size, num_classes=config.num_classes,
                         depth=config.depth, width=config.width)
    # Batch belongs to the input tensor; YOLOXNano parameters are shared by images.
    x = mesh_tensor(config.batch_size, *detector.image_shape()[1:], tile_shape=(1, 1) + context.default_tile_shape,
                    preferred_mem=MeshMemoryType.DEVICE_MEMORY)
    outputs = detector.forward(x)
    if tuple(output.shape for output in outputs) != config.output_shapes:
        raise RuntimeError(f"Unexpected YOLOXNano output shapes: {[o.shape for o in outputs]}.")
    return tuple(mesh_store(output, mesh_tensor(
        *output.shape, tile_shape=output.tile_shape, preferred_mem=MeshMemoryType.DEVICE_MEMORY))
        for output in outputs)


@dataclass(frozen=True)
class SyntheticWorkloadConfig:
    """E1 defaults; smaller dimensions can be used for execution smoke tests.

    CNN: four Conv/ReLU/MaxPool blocks (eight feature layers), then Linear.
    MLP: seven hidden Linear/ReLU layers and one output Linear layer.
    Workload names describe the intended reuse pattern, not measured stalls.
    """

    image_size: int = 224
    num_classes: int = 1000
    cnn_channels: tuple[int, ...] = (32, 64, 128, 256)
    mlp_hidden_dim: int = 1024

    def __post_init__(self):
        for name in ("image_size", "num_classes", "mlp_hidden_dim"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if self.image_size % 16:
            raise ValueError("image_size must be divisible by 16 for four pooling layers.")
        channels = tuple(self.cnn_channels)
        if len(channels) != 4 or any(isinstance(c, bool) or not isinstance(c, int) or c <= 0
                                      for c in channels):
            raise ValueError("cnn_channels must contain four positive integers.")
        object.__setattr__(self, "cnn_channels", channels)

    @property
    def image_shape(self):
        return (1, self.image_size, self.image_size, 3)

    def metadata(self):
        """Record all dimensions and graph choices needed to reproduce a run."""
        return {**asdict(self), "input_shape": self.image_shape,
                "output_shape": (1, self.num_classes),
                "cnn_feature_layers": 8, "cnn_convolutions": 4,
                "cnn_pooling_layers": 4, "cnn_kernel_size": 3,
                "cnn_pool_size": 2, "cnn_classifier_layers": 1,
                "mlp_linear_layers": 8, "activation": "relu",
                "flatten": "materialized copy to a contiguous row vector",
                "independent_weights_per_workload": True,
                "input_residency": "device_memory", "output_residency": "device_memory"}


def _flatten_for_linear(tensor):
    """Materialize NHWC padding into a row vector without an invalid view.

    A padded image/feature tile cannot generally be flattened with a zero-copy
    reshape. The simulator's range-aware store models the required layout copy.
    """
    context = get_global_mesh_device_context()
    vector = mesh_tensor(tensor.shape[0], math.prod(tensor.shape[1:]),
                         tile_shape=(1, context.default_tile_shape[-1]))
    return mesh_store(tensor, vector)


def build_synthetic_workload(kind: str, config: SyntheticWorkloadConfig | None = None):
    """Emit one independent batch-one inference inside a compiler context.

    Parameters are fresh descriptors in device memory for every invocation;
    colocated requests do not accidentally share weights through a model cache.
    Input placement and simulated reads are included, while host preprocessing
    and numeric training/accuracy evaluation are outside this synthetic graph.
    """
    if kind not in WORKLOAD_KINDS:
        raise ValueError(f"Unknown synthetic workload: {kind}.")
    config = SyntheticWorkloadConfig() if config is None else config
    context = get_global_mesh_device_context()
    if context is None:
        raise RuntimeError("Build a workload inside a MeshDeviceRuntimeContext.")
    width = context.default_tile_shape[-1]
    x = mesh_tensor(*config.image_shape,
                    tile_shape=(1, 1, context.default_tile_shape[-2], width),
                    preferred_mem=MeshMemoryType.DEVICE_MEMORY)
    if kind == "compute_intensive":
        for channels in config.cnn_channels:
            weight = mesh_parameter(3, 3, channels, x.shape[-1],
                                    tile_shape=(1, 1) + context.default_tile_shape)
            bias = mesh_parameter(channels)
            x = mesh_relu(mesh_conv2d(x, weight, bias, padding=1))
            x = mesh_max_pool2d(x, kernel_size=2, stride=2)
        x = _flatten_for_linear(x)
        x = mesh_linear(x, mesh_parameter(config.num_classes, x.shape[-1]),
                        mesh_parameter(config.num_classes))
    else:
        x = _flatten_for_linear(x)
        for _ in range(7):
            x = mesh_relu(mesh_linear(
                x, mesh_parameter(config.mlp_hidden_dim, x.shape[-1]),
                mesh_parameter(config.mlp_hidden_dim)))
        x = mesh_linear(x, mesh_parameter(config.num_classes, x.shape[-1]),
                        mesh_parameter(config.num_classes))
    output = mesh_tensor(1, config.num_classes, tile_shape=(1, width),
                         preferred_mem=MeshMemoryType.DEVICE_MEMORY)
    return mesh_store(x, output)
