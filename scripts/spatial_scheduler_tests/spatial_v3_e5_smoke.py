"""Run one real e5.1 YOLOX-Nano camera request with bounded V3 search.

Run from the repository root with:
    PYTHONPATH=srcs python scripts/spatial_v3_e5_smoke.py
"""

from e5_1_small_collocation import common
from neuromta.system.software.implementation.spatial_v3.spatial import (
    SpatialCompiler, SpatialRuntime, SpatialScheduler,
)
from neuromta.system.software.implementation.spatial_v3.spatial_utils import SpatialAdmissionPolicy


def main():
    original_build_requests = common.build_requests
    common.build_requests = lambda: original_build_requests()[:1]
    try:
        count, cycle, seconds, profile_dir = common.run_experiment(
            "run_spatial_v3_smoke", SpatialCompiler,
            lambda device, debug: SpatialRuntime(
                device,
                scheduler=SpatialScheduler(
                    policy=common.create_scheduler(),
                    admission_policy=SpatialAdmissionPolicy(
                        window_cap=2, seed_probe_budget=0)),
                enable_debug_log=debug),
            enable_debug_log=False)
    finally:
        common.build_requests = original_build_requests
    print(f"Completed {count} kernels at cycle {cycle} in {seconds:.3f} s")
    print(f"Profiles: {profile_dir}")


if __name__ == "__main__":
    main()
