"""Run real, reduced Qwen prefill and decode graphs through both e2 scripts.

Run from the repository root with:
    PYTHONPATH=srcs python scripts/spatial_v3_e2_smoke.py
"""

from e2_scheduling_efficiency import (
    run_spatial_encode_decode, run_spatial_encode_prefill,
)
from neuromta.system.software.api import mesh_kv_cache
from neuromta.system.software.nn.qwen2_5_omni import Qwen2_5_Omni
from neuromta.system.software.implementation.spatial_v3.spatial import (
    SpatialRuntime, SpatialScheduler,
)
from neuromta.system.software.implementation.spatial_v3.spatial_utils import SpatialAdmissionPolicy


def reduced_model():
    """Keep Qwen operations and views while bounding work and weight storage."""
    return Qwen2_5_Omni(
        hidden_dim=128, intermediate_dim=256, num_layers=1,
        num_heads=2, num_kv_heads=1, vocab_size=256, max_seq_len=256,
        vision_hidden_dim=64, vision_intermediate_dim=128,
        vision_num_layers=1, vision_num_heads=2, vision_max_tokens=256,
        vision_window_size=14, vision_full_attention_layers=(),
    )


def reduced_cache(**_):
    return mesh_kv_cache(
        batch_size=1, max_seq_len=256, num_layers=1,
        num_kv_heads=1, head_dim=64)


def bounded_runtime(device, scheduler, enable_debug_log):
    return SpatialRuntime(
        device, scheduler=SpatialScheduler(
            policy=scheduler,
            admission_policy=SpatialAdmissionPolicy(
                window_cap=2, seed_probe_budget=0)),
        enable_debug_log=enable_debug_log)


def main():
    for module in (run_spatial_encode_prefill, run_spatial_encode_decode):
        module.Qwen2_5_Omni = reduced_model
        module.mesh_kv_cache = reduced_cache
        module.SpatialRuntime = bounded_runtime
    common = dict(
        n_video_requests=0, prompt_length=1, text_arrival=0,
        enable_debug_log=False, mesh_accel_config_name="medium")
    run_spatial_encode_prefill.run(**common)
    run_spatial_encode_decode.run(**common, decode_tokens=1)


if __name__ == "__main__":
    main()
