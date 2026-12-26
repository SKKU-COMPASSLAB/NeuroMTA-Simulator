"""Models and request scenarios for hardware DSE sweeps.

A scenario is a tuple of request streams. A stream releases `count` requests of
one model at offset_ms + i * period_ms, every request with the same response
SLO, and owns one Virtual domain whose relative size is `share`.

Scheduling policies differ only when requests overlap. A single request issues
its kernels strictly in program order, so Sequential, Preemptive, and Virtual
(one full-mesh domain) are identical by construction; only Spatial, which
resizes kernels, can change one request's latency.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
import json
import math
from pathlib import Path
import re

from scripts.experiments.common.workload_setup import (
    FSD_PERIOD_MS, FSD_SLO_MS, SyntheticWorkloadConfig, VisionWorkloadConfig,
    build_synthetic_workload, build_vision_workload,
)


__all__ = ["MODELS", "PRESETS", "DEFAULT_SCENARIO", "ModelSpec", "StreamSpec", "Scenario",
           "parse_stream", "load_scenario", "build_stream_workload", "describe_models"]


@dataclass(frozen=True)
class ModelSpec:
    """One buildable model: defaults for its parameters, SLO, and release period."""

    model: str
    params: dict
    slo_ms: float | None
    period_ms: float
    batched: bool = True


MODELS = {
    "camera.det": ModelSpec("YOLOXNano", {"image_size": 416, "depth": 0.33, "width": 0.25, "num_classes": 10},
                            FSD_SLO_MS["camera.det"], FSD_PERIOD_MS["camera.det"]),
    "lane.seg": ModelSpec("FastSCNN", {"image_size": (512, 1024), "expansion": 6, "num_classes": 19},
                          FSD_SLO_MS["lane.seg"], FSD_PERIOD_MS["lane.seg"]),
    "driver.monitor": ModelSpec("MobileNetV3Small", {"image_size": 224, "width": 1.0, "num_classes": 4},
                                FSD_SLO_MS["driver.monitor"], FSD_PERIOD_MS["driver.monitor"]),
    # E1 synthetic graphs: batch one, no default SLO.
    "synthetic.compute": ModelSpec("SyntheticCNN", {"image_size": 224, "num_classes": 1000}, None, 0.0, False),
    "synthetic.memory": ModelSpec("SyntheticMLP", {"image_size": 224, "num_classes": 1000, "hidden_dim": 1024},
                                  None, 0.0, False),
}
# Short --stream keys for the scheduling fields; any other key is a model parameter.
ALIASES = {"period": "period_ms", "offset": "offset_ms", "slo": "slo_ms"}
NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def _integer(value, name, minimum=1):
    if isinstance(value, str):
        try:
            value = int(value)
        except ValueError:
            raise ValueError(f"{name} must be an integer, got {value!r}.") from None
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return value


def _real(value, name, *, positive=False):
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            raise ValueError(f"{name} must be a number, got {value!r}.") from None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
            or value < 0 or (positive and value == 0):
        raise ValueError(f"{name} must be {'positive' if positive else 'nonnegative'} and finite.")
    return float(value)


def _image_shape(value, name):
    """Accept 512, "512x1024", or [512, 1024] for a (height, width) input."""
    if isinstance(value, str):
        parts = value.lower().split("x")
        value = parts[0] if len(parts) == 1 else parts
    values = (value, value) if not isinstance(value, (list, tuple)) else tuple(value)
    if len(values) != 2:
        raise ValueError(f"{name} must be SIZE or HEIGHTxWIDTH.")
    return tuple(_integer(v, name) for v in values)


def _model_params(kind, params, batch):
    """Merge parameters over the model defaults, coerce types, and validate."""
    spec = MODELS[kind]
    unknown = set(params) - set(spec.params)
    if unknown:
        raise ValueError(f"{kind}: unknown parameter(s) {sorted(unknown)}; "
                         f"valid: {sorted(spec.params)} plus name, count, period, offset, slo, batch, share.")
    merged = {**spec.params, **params}
    for key, default in spec.params.items():
        label = f"{kind}.{key}"
        if isinstance(default, tuple):
            merged[key] = _image_shape(merged[key], label)
        elif isinstance(default, int):
            merged[key] = _integer(merged[key], label)
        else:
            merged[key] = _real(merged[key], label, positive=True)
    if kind == "camera.det":
        VisionWorkloadConfig(merged["image_size"], merged["num_classes"], merged["depth"], merged["width"], batch)
    elif kind == "lane.seg":
        if any(v < 192 or v % 32 for v in merged["image_size"]):
            raise ValueError("lane.seg.image_size must be two multiples of 32 of at least 192.")
    elif kind == "driver.monitor":
        if merged["image_size"] % 32:
            raise ValueError("driver.monitor.image_size must be divisible by 32.")
    else:
        SyntheticWorkloadConfig(merged["image_size"], merged["num_classes"],
                                mlp_hidden_dim=merged.get("hidden_dim", 1024))
    return merged


@dataclass(frozen=True)
class StreamSpec:
    """Requests of one model released periodically under one SLO.

    Unset period_ms and slo_ms take the model's defaults. The Virtual scheduler
    gives each stream one domain; `share` is its relative domain size.
    """

    kind: str
    name: str = ""
    count: int = 1
    period_ms: float | None = None
    offset_ms: float = 0.0
    slo_ms: float | None = None
    batch: int = 1
    share: int = 1
    params: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.kind not in MODELS:
            raise ValueError(f"Unknown model kind {self.kind!r}; choose from {sorted(MODELS)}.")
        spec = MODELS[self.kind]
        name = self.name or self.kind
        if not NAME_PATTERN.fullmatch(name):
            raise ValueError(f"Stream name {name!r} may use only letters, digits, '.', '_' and '-'.")
        batch = _integer(self.batch, f"{name}.batch")
        if not spec.batched and batch != 1:
            raise ValueError(f"{self.kind} supports only batch=1.")
        slo = spec.slo_ms if self.slo_ms is None else self.slo_ms
        if slo is None:
            raise ValueError(f"{name}: {self.kind} has no default SLO; set slo=<ms>.")
        values = {
            "name": name, "count": _integer(self.count, f"{name}.count"),
            "period_ms": _real(spec.period_ms if self.period_ms is None else self.period_ms,
                               f"{name}.period_ms"),
            "offset_ms": _real(self.offset_ms, f"{name}.offset_ms"),
            "slo_ms": _real(slo, f"{name}.slo_ms", positive=True), "batch": batch,
            "share": _integer(self.share, f"{name}.share"),
            "params": _model_params(self.kind, dict(self.params), batch)}
        for key, value in values.items():
            object.__setattr__(self, key, value)

    @property
    def model(self):
        return MODELS[self.kind].model

    def arrivals_ms(self):
        return [self.offset_ms + release * self.period_ms for release in range(self.count)]

    def to_dict(self):
        return {**asdict(self), "params": {k: list(v) if isinstance(v, tuple) else v
                                           for k, v in self.params.items()}}


@dataclass(frozen=True)
class Scenario:
    """Named streams; passed to simulate_workloads as its workload config."""

    name: str
    streams: tuple[StreamSpec, ...]

    def __post_init__(self):
        streams = tuple(s if isinstance(s, StreamSpec) else StreamSpec(**s) for s in self.streams)
        if not streams:
            raise ValueError("A scenario needs at least one stream.")
        names = [s.name for s in streams]
        if len(set(names)) != len(names):
            raise ValueError(f"Stream names must be unique, got {names}; set name=<id> on repeated kinds.")
        object.__setattr__(self, "streams", streams)

    @property
    def names(self):
        return tuple(s.name for s in self.streams)

    @property
    def shares(self):
        """Virtual domain ratios in stream order."""
        return tuple(s.share for s in self.streams)

    def stream(self, name):
        return self.streams[self.names.index(name)]

    def requests(self):
        """Request IDs `<stream>.<release>`, sorted by arrival, then stream order."""
        requests = [{"workload_id": f"{s.name}.{release}", "stream": s.name, "kind": s.kind,
                     "arrival_ms": arrival, "slo_ms": s.slo_ms, "domain_index": index}
                    for index, s in enumerate(self.streams) for release, arrival in enumerate(s.arrivals_ms())]
        return sorted(requests, key=lambda r: r["arrival_ms"])

    def to_dict(self):
        return {"name": self.name, "streams": [s.to_dict() for s in self.streams]}

    @classmethod
    def from_dict(cls, data):
        unknown = set(data) - {"name", "streams"}
        if unknown:
            raise ValueError(f"Unknown scenario field(s) {sorted(unknown)}.")
        return cls(data.get("name", "custom"), tuple(StreamSpec(**s) for s in data["streams"]))

    def metadata(self):
        """Recorded by simulate_workloads as each run's workload_config."""
        return {**self.to_dict(), "requests": self.requests(),
                "models": {s.name: s.model for s in self.streams},
                "input_residency": "device_memory", "output_residency": "device_memory",
                "independent_weights_per_workload": True,
                "postprocessing": "raw model outputs; decoding, NMS and host processing excluded"}


_FSD = (StreamSpec("camera.det", count=4, batch=4, share=2),
        StreamSpec("lane.seg", count=5), StreamSpec("driver.monitor", count=8))
PRESETS = {
    # One batch-four camera request: the original E0 SLO-sizing case.
    "camera_single": Scenario("camera_single", (StreamSpec("camera.det", batch=4),)),
    # Four batch-one cameras released together, one Virtual domain each.
    "camera_independent": Scenario("camera_independent", tuple(
        StreamSpec("camera.det", name=f"camera.{camera}") for camera in ("front", "left", "right", "rear"))),
    # One release of each FSD task at cycle zero; Virtual ratio 2:1:1.
    "fsd_burst": Scenario("fsd_burst", tuple(StreamSpec(s.kind, batch=s.batch, share=s.share) for s in _FSD)),
    # E3: a 200 ms window of periodic camera, lane, and driver releases.
    "fsd_periodic": Scenario("fsd_periodic", _FSD),
}
DEFAULT_SCENARIO = "camera_single"
STREAM_FIELDS = {f.name for f in fields(StreamSpec)} - {"kind", "params"}


def parse_stream(text):
    """Parse `KIND[:key=value,...]`, e.g. `camera.det:count=4,period=50,batch=4,image_size=320`."""
    kind, _, options = text.partition(":")
    values, params = {"kind": kind.strip()}, {}
    for item in filter(None, (part.strip() for part in options.split(","))):
        key, separator, value = item.partition("=")
        if not separator or not key.strip():
            raise ValueError(f"Stream option {item!r} must be key=value.")
        key = ALIASES.get(key.strip(), key.strip())
        target = values if key in STREAM_FIELDS else params
        if key in target:
            raise ValueError(f"Stream option {key!r} is repeated.")
        target[key] = value.strip()
    return StreamSpec(**values, params=params)


def load_scenario(value):
    """A preset name or the path of a JSON file holding Scenario.to_dict()."""
    if value in PRESETS:
        return PRESETS[value]
    path = Path(value)
    if path.suffix != ".json":
        raise ValueError(f"Unknown scenario {value!r}; choose a preset {sorted(PRESETS)} or a .json file.")
    with path.open() as stream:
        data = json.load(stream)
    return Scenario.from_dict({"name": path.stem, **data})


def build_stream_workload(stream_name, scenario):
    """Emit one request of the stream's model inside a compiler context."""
    from neuromta.system.software.api import (
        MeshMemoryType, get_global_mesh_device_context, mesh_store, mesh_tensor,
    )

    stream = scenario.stream(stream_name)
    p = stream.params
    if stream.kind == "camera.det":
        return build_vision_workload(VisionWorkloadConfig(
            p["image_size"], p["num_classes"], p["depth"], p["width"], batch_size=stream.batch))
    if stream.kind.startswith("synthetic."):
        return build_synthetic_workload(
            "compute_intensive" if stream.kind == "synthetic.compute" else "memory_intensive",
            SyntheticWorkloadConfig(p["image_size"], p["num_classes"], mlp_hidden_dim=p.get("hidden_dim", 1024)))
    context = get_global_mesh_device_context()
    if context is None:
        raise RuntimeError("Build a workload inside a MeshDeviceRuntimeContext.")
    if stream.kind == "lane.seg":
        from neuromta.system.software.nn.fast_scnn import FastSCNN

        model = FastSCNN(image_size=p["image_size"], num_classes=p["num_classes"], expansion=p["expansion"])
        expected = (stream.batch, *p["image_size"], p["num_classes"])
    else:
        from neuromta.system.software.nn.mobilenetv3 import MobileNetV3Small

        model = MobileNetV3Small(image_size=p["image_size"], num_classes=p["num_classes"],
                                 width_multiplier=p["width"])
        expected = (stream.batch, p["num_classes"])
    # Batch belongs to the input tensor; the model's parameters are shared.
    x = mesh_tensor(stream.batch, *model.image_shape()[1:], tile_shape=(1, 1) + context.default_tile_shape,
                    preferred_mem=MeshMemoryType.DEVICE_MEMORY)
    output = model.forward(x)
    if output.shape != expected:
        raise RuntimeError(f"Unexpected {stream.kind} output shape: {output.shape}.")
    return mesh_store(output, mesh_tensor(*output.shape, tile_shape=output.tile_shape,
                                         preferred_mem=MeshMemoryType.DEVICE_MEMORY))


def describe_models():
    """Text listing of model kinds and presets for --list-models."""
    lines = ["Model kinds (--stream KIND:key=value,...):"]
    for kind, spec in MODELS.items():
        params = ", ".join(f"{k}={'x'.join(map(str, v)) if isinstance(v, tuple) else v}"
                           for k, v in spec.params.items())
        slo = "required" if spec.slo_ms is None else f"{spec.slo_ms:g} ms"
        lines.append(f"  {kind:<18} {spec.model:<17} slo={slo}, period={spec.period_ms:g} ms, "
                     f"batch={'any' if spec.batched else '1'}; {params}")
    lines.append("Stream keys: name, count, period (ms), offset (ms), slo (ms), batch, share (Virtual ratio).")
    lines.append("Presets (--scenario NAME):")
    for name, scenario in PRESETS.items():
        streams = "; ".join(f"{s.name} x{s.count}" + (f" every {s.period_ms:g} ms" if s.count > 1 else "")
                            + f", batch {s.batch}, share {s.share}" for s in scenario.streams)
        lines.append(f"  {name:<18} {streams}")
    return "\n".join(lines)
