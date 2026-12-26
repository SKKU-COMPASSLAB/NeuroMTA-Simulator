"""Paper scenarios, runtime options and figure identities; no simulator imports.

Sequential runs a workload through completion; Preemptive switches at kernel
boundaries; Virtual uses static spatial partitions sharing DMA. RESPAS enables
both demand-based resizing and NoC pressure-aware placement in Spatial.
"""

SCENARIOS = ("adas", "vr", "ar")
SCHEMA_VERSION = 1
COMPILER_MESH_POLICY = "integer_dimensions"
SPATIAL_RESIZE_POLICY = "bounded_area_shapes_strict_disable"
SPATIAL_ADMISSION_POLICY = "aging_guarded_bypass"
SPATIAL_PLACEMENT_POLICY = "noc_bank_distance_pressure_variants"
SPATIAL_LOCALITY_MODEL = {"weighting": "logical_input_bytes_uniform_banks",
                          "normalization": "domain_max_when_locality_enabled"}
VARIANTS = {
    "sequential": {"runtime_scheduler": "sequential"},
    "preemptive": {"runtime_scheduler": "preemptive"},
    "virtual": {"runtime_scheduler": "virtual"},
    "spatial": {"runtime_scheduler": "spatial", "resize_for_ready_kernels": False, "noc_weight": 0.0, "resize_threshold": 0.5},
    "spatial_resizing": {"runtime_scheduler": "spatial", "resize_for_ready_kernels": True, "noc_weight": 0.0, "resize_threshold": 0.5},
    "spatial_pressure": {"runtime_scheduler": "spatial", "resize_for_ready_kernels": False, "noc_weight": 1.0, "resize_threshold": 0.5},
    "respas": {"runtime_scheduler": "spatial", "resize_for_ready_kernels": True, "noc_weight": 1.0, "resize_threshold": 0.5},
}


def scheduler_variants(locality_weight=1.0, resize_threshold=0.5):
    """Enable bank locality only for Spatial + Pressure and RESPAS."""
    return {name: {**settings, **({"locality_weight": locality_weight if name in ("spatial_pressure", "respas") else 0.0,
                                  "resize_threshold": resize_threshold}
                  if settings["runtime_scheduler"] == "spatial" else {})}
            for name, settings in VARIANTS.items()}


# Figure display names; scheduler identifiers remain unchanged.
LABELS = dict(zip(VARIANTS, ("Sequential", "Preemptive", "Static", "Spatial", "Spatial + Resize", "Spatial + Pressure", "RESPAS")))
COLORS = dict(zip(VARIANTS, ("#8C8C8C", "#F28E2B", "#4C78A8", "#59A14F", "#B07AA1", "#76B7B2", "#E15759")))
WORKLOAD_LABELS = {
    "adas": {"object.det": "OD", "road.seg": "RS", "driver.monitor": "DM"},
    "vr": {"hand.track": "HT", "eye.pipeline": "ES/GE"},
    "ar": {"speech.pipeline": "KD/SR", "semantic.seg": "SS", "object.det": "OD", "depth.est": "DE", "plane.det": "PD"},
}
FIGURES = {
    "fig_1_response_time": ("sequential", "preemptive", "virtual", "respas"),
    "fig_2_ablation_study": ("spatial", "spatial_resizing", "spatial_pressure", "respas"),
}
