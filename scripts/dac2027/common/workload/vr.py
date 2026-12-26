"""Single-shot VR: hand tracking and the eye segmentation/gaze pipeline."""

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path

from . import validate_periods


# The scenario defines three tasks. Gaze estimation depends on eye segmentation, so
# each eye.pipeline request executes both in order and partition B stays one runner kind.
TASKS = ("hand.tracking", "eye.segmentation", "gaze.estimation")
WORKLOADS = ("hand.track", "eye.pipeline")
WORKLOAD_LABELS = ("Hand tracking", "Eye pipeline (ES+GE)")
TASK_KINDS = dict(zip(TASKS, ("hand.track", "eye.pipeline", "eye.pipeline")))
SLO_MS = dict(zip(WORKLOADS, (30.0, 25.0)))
DOMAIN_SIZE_RATIO = (1, 1)
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "default_vr_config.json"
# HandShapePose has a stem stride of 4 and four encoder poolings; RITNet pools four times.
HAND_IMAGE_STRIDE = 64
SEGMENTATION_MINIMUM_IMAGE_SIZE = 16
HAND_MESH_VERTICES = 1280


def _is_positive_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _tasks_of(kind):
    return tuple(task for task in TASKS if TASK_KINDS[task] == kind)


@dataclass(frozen=True)
class VRWorkloadConfig:
    """Settings per VR task; every request processes a single frame."""

    device_config: str = "medium"
    icnt_flit_size: int | str = "16B"
    icnt_channel_speedup: int = 1
    icnt_injection_speedup: int = 1
    icnt_egress_speedup: int = 1
    ccg_ops_per_seconds: int | float | str = "8GOPS"
    dma_ch_per_instance: int = 1
    hand_image_size: int = 128
    hand_num_joints: int = 21
    hand_num_stacks: int = 2
    hand_num_features: int = 128
    segmentation_image_size: tuple[int, int] = (100, 160)
    segmentation_num_channels: int = 1
    segmentation_num_classes: int = 4
    gaze_image_size: tuple[int, int] = (100, 160)
    gaze_num_channels: int = 3
    gaze_output_dim: int = 3
    domain_size_ratio: tuple[int, ...] = DOMAIN_SIZE_RATIO
    period_ms: dict[str, float] | None = None
    slo_ms: dict[str, float] | None = field(default_factory=lambda: dict(SLO_MS))

    def __post_init__(self):
        validate_periods(self.period_ms, WORKLOADS)
        for name in ("hand_image_size", "hand_num_joints", "hand_num_stacks", "hand_num_features", "segmentation_num_channels", "segmentation_num_classes",
                     "gaze_num_channels", "gaze_output_dim"):
            if not _is_positive_int(getattr(self, name)):
                raise ValueError(f"{name} must be a positive integer.")
        if self.hand_image_size % HAND_IMAGE_STRIDE:
            raise ValueError(f"hand_image_size must be a multiple of {HAND_IMAGE_STRIDE}.")
        if self.hand_num_features % 2:
            raise ValueError("hand_num_features must be even.")
        if (not isinstance(self.segmentation_image_size, (list, tuple)) or len(self.segmentation_image_size) != 2
                or any(not _is_positive_int(v) or v < SEGMENTATION_MINIMUM_IMAGE_SIZE for v in self.segmentation_image_size)):
            raise ValueError(f"segmentation_image_size must contain two integers of at least {SEGMENTATION_MINIMUM_IMAGE_SIZE}.")
        if not isinstance(self.gaze_image_size, (list, tuple)) or len(self.gaze_image_size) != 2 or not all(_is_positive_int(v) for v in self.gaze_image_size):
            raise ValueError("gaze_image_size must contain two positive integers.")
        ratios = self.domain_size_ratio
        if not isinstance(ratios, (list, tuple)) or len(ratios) != len(WORKLOADS) or not all(_is_positive_int(value) for value in ratios):
            raise ValueError("domain_size_ratio must contain one positive integer per VR workload kind.")
        if sum(ratios) & (sum(ratios) - 1):
            raise ValueError("domain_size_ratio must have a power-of-two sum.")
        if self.slo_ms is not None:
            values = self.slo_ms
            if not isinstance(values, dict) or set(values) != set(WORKLOADS) or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in values.values()):
                raise ValueError("slo_ms must be None or contain a positive finite budget for every workload kind.")

    def input_shape(self, task):
        return {"hand.tracking": (1, self.hand_image_size, self.hand_image_size, 3),
                "eye.segmentation": (1, *self.segmentation_image_size, self.segmentation_num_channels),
                "gaze.estimation": (1, *self.gaze_image_size, self.gaze_num_channels)}[task]

    def output_shapes(self, task):
        heatmap_size = self.hand_image_size // 4
        return {"hand.tracking": ((1, heatmap_size, heatmap_size, self.hand_num_joints), (1, HAND_MESH_VERTICES, 3), (1, self.hand_num_joints * 3)),
                "eye.segmentation": ((1, *self.segmentation_image_size, self.segmentation_num_classes),),
                "gaze.estimation": ((1, self.gaze_output_dim),)}[task]

    def metadata(self):
        models = dict(zip(TASKS, ("HandShapePose", "RITNet", "FBNetC")))
        return {**asdict(self),
                "tasks": {task: {"kind": TASK_KINDS[task], "model": models[task], "input_shape": self.input_shape(task), "output_shapes": self.output_shapes(task)} for task in TASKS},
                "execution": "each eye.pipeline request runs eye.segmentation, then gaze.estimation on its output",
                "inference": "batch normalization folded into convolutions; dropout disabled",
                "input_residency": "DEVICE_MEMORY", "output_residency": "DEVICE_MEMORY",
                "weights": "shared parameter storage per model across requests in one simulation",
                "boundary": "raw network outputs; host preprocessing and heatmap decoding excluded"}


Config = VRWorkloadConfig


def build_requests(config):
    """Submit each compiled workload once, at timestamp zero."""
    return [{"workload_id": f"{kind}.0", "workload_kind": kind, "arrival_ms": 0.,
             "domain_index": index,
             **({"slo_ms": config.slo_ms[kind]} if config.slo_ms is not None else {})}
            for index, kind in enumerate(WORKLOADS)]


def build_workload(kind, config, *, models=None):
    """Emit one request graph and explicitly store each task's final outputs in DRAM."""
    from neuromta.system.software.api import (
        MeshMemoryType, get_global_mesh_device_context, mesh_store, mesh_tensor,
    )
    from neuromta.system.software.nn.fbnet_c import FBNetC
    from neuromta.system.software.nn.hand_shape_pose import HandShapePose
    from neuromta.system.software.nn.ritnet import RITNet

    models = {} if models is None else models
    context = get_global_mesh_device_context()
    if context is None:
        raise RuntimeError("Build VR workloads inside a MeshDeviceRuntimeContext.")

    def task_input(task):
        return mesh_tensor(*config.input_shape(task), tile_shape=(1, 1) + context.default_tile_shape, preferred_mem=MeshMemoryType.DEVICE_MEMORY)

    def checked(task, outputs):
        if tuple(item.shape for item in outputs) != config.output_shapes(task):
            raise RuntimeError(f"Unexpected {task} output shapes: {[item.shape for item in outputs]}.")
        return outputs

    if kind == "hand.track":
        model = models["hand.tracking"] if "hand.tracking" in models else HandShapePose(image_size=config.hand_image_size, num_joints=config.hand_num_joints, num_stacks=config.hand_num_stacks, num_features=config.hand_num_features)
        models["hand.tracking"] = model
        outputs = checked("hand.tracking", tuple(model.forward(task_input("hand.tracking"))))
    elif kind == "eye.pipeline":
        segmentation_model = models["eye.segmentation"] if "eye.segmentation" in models else RITNet(image_size=tuple(config.segmentation_image_size), num_classes=config.segmentation_num_classes, num_channels=config.segmentation_num_channels)
        models["eye.segmentation"] = segmentation_model
        segmentation = checked("eye.segmentation", (segmentation_model.forward(task_input("eye.segmentation")),))
        # Reading the segmentation result is what orders gaze estimation after it.
        gaze_input = mesh_store(segmentation[0], mesh_tensor(*config.input_shape("gaze.estimation"), tile_shape=segmentation[0].tile_shape, dtype=segmentation[0].dtype))
        gaze_model = models["gaze.estimation"] if "gaze.estimation" in models else FBNetC(image_size=tuple(config.gaze_image_size), num_outputs=config.gaze_output_dim, num_channels=config.gaze_num_channels)
        models["gaze.estimation"] = gaze_model
        outputs = segmentation + checked("gaze.estimation", (gaze_model.forward(gaze_input),))
    else:
        raise ValueError(f"Unknown VR workload: {kind}.")
    return tuple(mesh_store(item, mesh_tensor(*item.shape, tile_shape=item.tile_shape, dtype=item.dtype,
                                              preferred_mem=MeshMemoryType.DEVICE_MEMORY)) for item in outputs)


def create_workload_builder(config):
    """Reuse model parameter identities while tracing independent requests."""
    models = {}

    def build(kind, settings):
        if settings != config:
            raise ValueError("Workload builder configuration cannot change within a simulation.")
        return build_workload(kind, settings, models=models)

    return build
