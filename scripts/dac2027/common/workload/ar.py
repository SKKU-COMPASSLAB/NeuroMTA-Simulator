"""Single-shot AR with a keyword-then-speech pipeline and four vision workloads."""

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path

from . import validate_periods


# The scenario defines six tasks. Speech recognition starts once keyword detection
# finishes, so each speech.pipeline request executes both in order as one runner kind.
TASKS = ("keyword.det", "speech.rec", "semantic.seg", "object.det", "depth.est", "plane.det")
WORKLOADS = ("speech.pipeline", "semantic.seg", "object.det", "depth.est", "plane.det")
WORKLOAD_LABELS = ("KD + SR", "Sem. seg.", "Obj. det.", "Depth est.", "Plane det.")
TASK_KINDS = dict(zip(TASKS, ("speech.pipeline", "speech.pipeline", "semantic.seg", "object.det", "depth.est", "plane.det")))
DOMAIN_IDS = ("A", "B", "C", "D", "E")
DOMAIN_SIZE_RATIO = (1, 1, 2, 2, 2)
VIRTUAL_PARTITIONS = dict(zip(WORKLOADS, DOMAIN_IDS))
# The speech pipeline keeps the former speech budget, measured from the request arrival.
SLO_MS = dict(zip(WORKLOADS, (250.0, 100.0, 75.0, 50.0, 50.0)))
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "default_ar_config.json"


def _positive_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


@dataclass(frozen=True)
class ARWorkloadConfig:
    """Synthetic request trace; model defaults preserve the six reference graphs."""

    device_config: str = "medium"
    icnt_flit_size: int | str = "16B"
    icnt_channel_speedup: int = 1
    icnt_injection_speedup: int = 1
    icnt_egress_speedup: int = 1
    ccg_ops_per_seconds: int | float | str = "8GOPS"
    dma_ch_per_instance: int = 1
    keyword_num_classes: int = 12
    speech_tokens: int = 128
    speech_input_dim: int = 512
    speech_num_layers: int = 24
    speech_num_heads: int = 8
    speech_ffn_dim: int = 2048
    speech_segment_length: int = 32
    speech_left_context_length: int = 16
    speech_right_context_length: int = 8
    speech_max_memory_size: int = 4
    segmentation_image_size: int = 224
    segmentation_num_classes: int = 150
    segmentation_head_width: int = 256
    object_image_size: int = 416
    object_num_classes: int = 80
    object_depth: float = .33
    object_width: float = .375
    depth_image_size: tuple[int, int] = (192, 256)
    depth_features: int = 64
    plane_image_size: tuple[int, int] = (192, 256)
    plane_num_planes: int = 10
    domain_size_ratio: tuple[int, ...] = DOMAIN_SIZE_RATIO
    virtual_partitions: dict[str, str] = field(default_factory=lambda: dict(VIRTUAL_PARTITIONS))
    period_ms: dict[str, float] | None = None
    slo_ms: dict[str, float] | None = field(default_factory=lambda: dict(SLO_MS))

    def __post_init__(self):
        validate_periods(self.period_ms, WORKLOADS)
        for name in ("keyword_num_classes", "speech_tokens", "speech_input_dim", "speech_num_layers", "speech_num_heads", "speech_ffn_dim", "speech_segment_length",
                     "segmentation_image_size", "segmentation_num_classes", "segmentation_head_width", "object_image_size", "object_num_classes", "depth_features", "plane_num_planes"):
            if not _positive_int(getattr(self, name)):
                raise ValueError(f"{name} must be a positive integer.")
        for name in ("speech_left_context_length", "speech_right_context_length", "speech_max_memory_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer.")
        if self.speech_input_dim % self.speech_num_heads:
            raise ValueError("speech_input_dim must be divisible by speech_num_heads.")
        if self.segmentation_image_size % 32 or self.object_image_size % 32:
            raise ValueError("Segmentation and object image sizes must be multiples of 32.")
        for name, stride in (("depth_image_size", 32), ("plane_image_size", 64)):
            size = getattr(self, name)
            if not isinstance(size, (tuple, list)) or len(size) != 2 or any(not _positive_int(v) or v % stride for v in size):
                raise ValueError(f"{name} must contain two positive multiples of {stride}.")
        if self.depth_features % 4:
            raise ValueError("depth_features must be divisible by 4.")
        for name in ("object_depth", "object_width"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite.")
        ratios = self.domain_size_ratio
        if not isinstance(ratios, (tuple, list)) or len(ratios) != len(DOMAIN_IDS) or not all(_positive_int(v) for v in ratios) or sum(ratios) & (sum(ratios) - 1):
            raise ValueError("domain_size_ratio must contain five positive integers with a power-of-two sum.")
        partitions = self.virtual_partitions
        if not isinstance(partitions, dict) or set(partitions) != set(WORKLOADS) or any(not isinstance(v, str) or v not in DOMAIN_IDS for v in partitions.values()) or set(partitions.values()) != set(DOMAIN_IDS):
            raise ValueError("virtual_partitions must assign every AR workload kind to the five partitions A through E.")
        if self.slo_ms is not None:
            values = self.slo_ms
            if not isinstance(values, dict) or set(values) != set(WORKLOADS) or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in values.values()):
                raise ValueError("slo_ms must be None or contain a positive finite budget for every workload kind.")

    def input_shape(self, task):
        return {"keyword.det": (1, 98, 40, 1), "speech.rec": (1, self.speech_tokens, self.speech_input_dim),
                "semantic.seg": (1, self.segmentation_image_size, self.segmentation_image_size, 3),
                "object.det": (1, self.object_image_size, self.object_image_size, 3),
                "depth.est": (1, *self.depth_image_size, 3), "plane.det": (1, *self.plane_image_size, 3)}[task]

    def output_shapes(self, task):
        candidates = sum((self.object_image_size // stride) ** 2 for stride in (8, 16, 32))
        return {"keyword.det": ((1, self.keyword_num_classes),), "speech.rec": ((1, self.speech_tokens, self.speech_input_dim),),
                "semantic.seg": ((1, self.segmentation_image_size, self.segmentation_image_size, self.segmentation_num_classes),),
                "object.det": ((1, candidates, self.object_num_classes + 5),), "depth.est": ((1, *self.depth_image_size, 1),),
                "plane.det": ((1, self.plane_num_planes, 3), (1, *self.plane_image_size, self.plane_num_planes + 1), (1, *self.plane_image_size, 1))}[task]

    def metadata(self):
        models = ("KeyRes8Narrow", "Emformer", "HRViTB1", "YOLOXTiny", "MiDaSV21Small", "PlaneNet")
        return {**asdict(self), "models": dict(zip(TASKS, models)), "task_kinds": dict(TASK_KINDS),
                "input_shapes": {task: self.input_shape(task) for task in TASKS},
                "output_shapes": {task: self.output_shapes(task) for task in TASKS},
                "input_residency": "DEVICE_MEMORY", "output_residency": "DEVICE_MEMORY",
                "weights": "shared parameter storage per model across requests in one simulation",
                "speech_state": "cold request with bounded state reused between encoder segments",
                "domain_ids": DOMAIN_IDS,
                "execution": "each speech.pipeline request runs keyword.det, stores its output, then runs speech.rec; no keyword score is evaluated",
                "trace_origin": "synthetic experiment baseline, not an XRBench timing trace",
                "boundary": "precomputed sensor features; NMS and PlaneNet CRF/geometry excluded; speech encoder only"}


Config = ARWorkloadConfig


def build_requests(config):
    """Submit each compiled workload once, at timestamp zero."""
    return [{"workload_id": f"{kind}.0", "workload_kind": kind, "arrival_ms": 0.,
             "domain_index": DOMAIN_IDS.index(config.virtual_partitions[kind]),
             **({"slo_ms": config.slo_ms[kind]} if config.slo_ms is not None else {})}
            for index, kind in enumerate(WORKLOADS)]


def create_workload_builder(config):
    """Keep models and speech state inside one worker/context, never in globals."""
    models = {}

    def build(kind, settings):
        from neuromta.system.software.api import MeshMemoryType, get_global_mesh_device_context, mesh_store, mesh_tensor
        from neuromta.system.software.nn.emformer import Emformer
        from neuromta.system.software.nn.hrvit import HRViTB1
        from neuromta.system.software.nn.key_resnet import KeyRes8Narrow
        from neuromta.system.software.nn.midas import MiDaSV21Small
        from neuromta.system.software.nn.planenet import PlaneNet
        from neuromta.system.software.nn.yolox_tiny import YOLOXTiny

        if settings != config:
            raise ValueError("AR builder configuration cannot change within a simulation.")
        if kind not in WORKLOADS:
            raise ValueError(f"Unknown AR workload: {kind}.")
        context = get_global_mesh_device_context()
        if context is None:
            raise RuntimeError("Build AR workloads inside a MeshDeviceRuntimeContext.")
        stored = ()
        # A request executes its kernels in build order, so speech.rec starts right after
        # keyword.det and its output store complete.
        for task in (task for task in TASKS if TASK_KINDS[task] == kind):
            if task not in models:
                constructors = {
                    "keyword.det": lambda: KeyRes8Narrow(num_classes=config.keyword_num_classes),
                    "speech.rec": lambda: Emformer(input_dim=config.speech_input_dim, num_layers=config.speech_num_layers,
                        num_heads=config.speech_num_heads, ffn_dim=config.speech_ffn_dim, segment_length=config.speech_segment_length,
                        left_context_length=config.speech_left_context_length, right_context_length=config.speech_right_context_length, max_memory_size=config.speech_max_memory_size),
                    "semantic.seg": lambda: HRViTB1(image_size=config.segmentation_image_size, num_classes=config.segmentation_num_classes, head_width=config.segmentation_head_width),
                    "object.det": lambda: YOLOXTiny(image_size=config.object_image_size, num_classes=config.object_num_classes, depth=config.object_depth, width=config.object_width),
                    "depth.est": lambda: MiDaSV21Small(image_size=tuple(config.depth_image_size), features=config.depth_features),
                    "plane.det": lambda: PlaneNet(image_size=tuple(config.plane_image_size), num_planes=config.plane_num_planes)}
                models[task] = constructors[task]()
            model = models[task]
            x = mesh_tensor(*config.input_shape(task), preferred_mem=MeshMemoryType.DEVICE_MEMORY)
            if task == "speech.rec":
                # One cold request; forward() keeps state between its internal segments.
                output, _ = model.forward(x)
                outputs = (output,)
            else:
                output = model.forward(x)
                outputs = output if isinstance(output, tuple) else (output,)
            if tuple(t.shape for t in outputs) != config.output_shapes(task):
                raise RuntimeError(f"Unexpected {task} output shapes: {[t.shape for t in outputs]}.")
            stored += tuple(mesh_store(t, mesh_tensor(*t.shape, tile_shape=t.tile_shape, dtype=t.dtype,
                                                      preferred_mem=MeshMemoryType.DEVICE_MEMORY)) for t in outputs)
        return stored

    return build


def build_workload(kind, config):
    """Build a standalone cold request; experiments use the stateful factory."""
    return create_workload_builder(config)(kind, config)
