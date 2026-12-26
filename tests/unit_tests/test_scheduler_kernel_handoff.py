"""One executor per admission, shared by scheduling and HostJob creation."""

from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig
from neuromta.system.software.implementation import sequential, preemptive, virtual, spatial
from neuromta.system.software.utils import runtime_utils
from neuromta.system.software.utils.runtime import MeshDeviceRuntimeWorkloadState
from neuromta.system.software.utils.scheduler import MeshDeviceScheduler
from test_compiled_kernel_execution import compile_one, kernels


class SchedulerKernelHandoffTest(unittest.TestCase):
    def prepare(self, runtime_type=spatial.SpatialRuntime, family="linear"):
        device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        runtime = runtime_type(device)
        workload, stats = compile_one(device, kernels()[family])
        runtime.submit(workload, workload_id="w0")
        return runtime, workload, stats

    def test_all_runtimes_reuse_exact_executor_and_never_build_in_materialize(self):
        for runtime_type in (sequential.SequentialRuntime, preemptive.PreemptiveRuntime,
                             virtual.VirtualRuntime, spatial.SpatialRuntime):
            for family in ("linear", "memcopy"):
                with self.subTest(runtime=runtime_type.__name__, family=family):
                    runtime, _, _ = self.prepare(runtime_type, family)
                    materializer = runtime.kernel_materializer
                    scheduler = materializer.scheduler
                    built, wrapped = [], []
                    original_build = runtime_utils.build_mesh_kernel
                    original_wrap = runtime_utils._materialize_mesh_kernel_job
                    original_materialize = materializer.materialize_kernel

                    def build(*args, **kwargs):
                        result = original_build(*args, **kwargs)
                        built.append(result)
                        return result

                    def wrap(device, mesh, kernel):
                        wrapped.append(kernel)
                        return original_wrap(device, mesh, kernel)

                    def materialize(*args, **kwargs):
                        self.assertEqual(len(scheduler._prepared_kernels), 1)
                        with patch.object(runtime_utils, "build_mesh_kernel", side_effect=AssertionError("rebuilt")), \
                             patch.object(runtime_utils, "_plan_kernel_prefetch", side_effect=AssertionError("replanned")), \
                             patch.object(runtime_utils, "_merge_bound_groups", side_effect=AssertionError("remerged")):
                            return original_materialize(*args, **kwargs)

                    with patch.object(runtime_utils, "build_mesh_kernel", side_effect=build), \
                         patch.object(runtime_utils, "_materialize_mesh_kernel_job", side_effect=wrap), \
                         patch.object(materializer, "materialize_kernel", side_effect=materialize):
                        self.assertEqual(runtime.run(collect_jobs=False), 1)
                    self.assertEqual(len(built), 1)
                    self.assertEqual(len(wrapped), 1)
                    self.assertIs(built[0], wrapped[0])
                    self.assertFalse(scheduler._prepared_kernels)
                    self.assertFalse(scheduler._kernel_prefetch_plans)

    def staged(self):
        runtime, workload, stats = self.prepare(family="memcopy")
        materializer = runtime.kernel_materializer
        # Use the real scheduler admission path, but stop before job wrapping.
        state = MeshDeviceRuntimeWorkloadState("w0", workload)
        action = next(action for action in workload.main_actions if action.kernel_id == "kernel.0")
        materializer.scheduler.schedule_actions(runtime._device_rt_context, [(action, state)])
        return runtime, workload, stats, state

    def test_missing_or_wrong_execution_and_changed_bindings_are_rejected(self):
        runtime, workload, stats, state = self.staged()
        materializer, context = runtime.kernel_materializer, runtime._device_rt_context
        scheduler = materializer.scheduler
        self.assertIsNone(scheduler._kernel_prefetch_plans[stats])
        with self.assertRaisesRegex(RuntimeError, "execution key"):
            materializer.materialize_kernel(context, workload, stats, execution_key=("other", 0, "kernel.0"))
        core = int(stats.ccg_tile_mesh.flat[0])
        old = context.ld_buffer_ptrs[core]
        context.ld_buffer_ptrs[core] = (old[0] + 8, old[1])
        with self.assertRaisesRegex(ValueError, "bindings changed"):
            materializer.run_kernel(state, "kernel.0")
        context.ld_buffer_ptrs[core] = old
        tensor = workload.get_tensor_stats(stats.kernel_desc.input_tensors[0])
        placement = tensor.tile_placement.copy()
        tensor.tile_placement.base_offset += tensor.tile_placement.page_stride_bytes
        with self.assertRaisesRegex(ValueError, "bindings changed"):
            materializer.materialize_kernel(context, workload, stats, execution_key=("w0", 0, "kernel.0"))
        tensor.place(placement)
        scheduler._prepared_kernels.pop(stats)
        with self.assertRaisesRegex(RuntimeError, "did not prepare"):
            materializer.run_kernel(state, "kernel.0")

    def test_changed_mesh_or_missing_prefetch_decision_cannot_be_rebuilt(self):
        runtime, workload, stats, state = self.staged()
        materializer, context = runtime.kernel_materializer, runtime._device_rt_context
        mesh = stats.ccg_tile_mesh.copy()
        other = context.device.get_ccg_tile_mesh()[-mesh.shape[0]:, -mesh.shape[1]:]
        stats.unplace()
        stats.place(other, allow_runtime_remap=True)
        with self.assertRaisesRegex(ValueError, "bindings changed"):
            materializer.materialize_kernel(context, workload, stats, execution_key=("w0", 0, "kernel.0"))
        stats.unplace()
        stats.place(mesh, allow_runtime_remap=True)
        materializer.scheduler._kernel_prefetch_plans.pop(stats)
        with self.assertRaisesRegex(RuntimeError, "reservation is missing"):
            materializer.run_kernel(state, "kernel.0")

    def test_standalone_scheduler_requires_explicit_builder(self):
        with self.assertRaisesRegex(RuntimeError, "Register a kernel materializer"):
            MeshDeviceScheduler()._build_kernel(None, None)

    def test_custom_executor_is_honored_by_spatial_and_cleanup_is_explicit(self):
        runtime, workload, stats = self.prepare(family="memcopy")
        class CustomMemCopy(runtime_utils.MeshMemCopyKernel):
            pass
        materializer = runtime.kernel_materializer
        materializer.replace_mesh_kernel_class(stats.kernel_desc.kernel_type, CustomMemCopy)
        captured = []
        original = runtime_utils._materialize_mesh_kernel_job
        def capture(device, mesh, kernel):
            captured.append(kernel)
            return original(device, mesh, kernel)
        with patch.object(runtime_utils, "_materialize_mesh_kernel_job", side_effect=capture):
            runtime.run(collect_jobs=False)
        self.assertIsInstance(captured[0], CustomMemCopy)
        runtime, workload, stats, state = self.staged()
        runtime.kernel_materializer.release_workload_bindings(workload)
        self.assertNotIn(stats, runtime.kernel_materializer.scheduler._prepared_kernels)
        runtime.kernel_materializer.release_kernel(state, "kernel.0")
        self.assertFalse(runtime.kernel_materializer.scheduler._kernel_prefetch_plans)
        runtime.kernel_materializer.scheduler.reset()
        self.assertFalse(runtime.kernel_materializer.scheduler._prepared_kernels)

    def test_non_spatial_finishes_all_tensor_placements_before_any_build(self):
        runtime, workload, stats = self.prepare(sequential.SequentialRuntime, "memcopy")
        # The base scheduler permits multiple independent kernels per batch.
        materializer = runtime_utils.MeshDeviceRuntimeKernelMaterialzer(MeshDeviceScheduler())
        materializer.register_context(runtime._device_rt_context)
        context = runtime._device_rt_context
        mesh = context.device.get_ccg_tile_mesh()
        states, actions = [], []
        for i in range(2):
            compiled, _ = compile_one(context.device, kernels()["linear"], manual=mesh[:1, i:i+1])
            state = MeshDeviceRuntimeWorkloadState(f"w{i}", compiled)
            action = next(action for action in compiled.main_actions if action.kernel_id == "kernel.0")
            actions.append((action, state))
            states.append(state)
        original = materializer._build_scheduled_kernel
        observed = []
        def build(*args, **kwargs):
            self.assertTrue(all(s.is_placed for state in states for s in state.compiled_workload.tensor_stats_map.values()))
            observed.append(deepcopy(context.local_cache_vacancy))
            return original(*args, **kwargs)
        materializer.scheduler._set_kernel_builder(build)
        scheduled, _ = materializer.scheduler.schedule_actions(context, actions)
        self.assertEqual(len(scheduled), 2)
        self.assertEqual(len(observed), 2)
        self.assertNotEqual(observed[0], observed[1])  # first prefetch is reserved
        banks = [bank for plan in materializer.scheduler._kernel_prefetch_plans.values()
                 if plan is not None for bank in plan.allocated_banks]
        for i, first in enumerate(banks):
            for second in banks[i+1:]:
                if first.owner_id == second.owner_id:
                    self.assertFalse(max(first.addr, second.addr) < min(first.addr + first.size, second.addr + second.size))

    def test_second_builder_failure_restores_non_spatial_batch(self):
        runtime, _, _ = self.prepare(preemptive.PreemptiveRuntime)
        # Use the base policy so both independent actions are selected at once.
        materializer = runtime_utils.MeshDeviceRuntimeKernelMaterialzer(MeshDeviceScheduler())
        context = runtime._device_rt_context
        materializer.register_context(context)
        states = []
        for i in range(2):
            compiled, _ = compile_one(context.device, kernels()["linear"], manual=context.device.get_ccg_tile_mesh()[:1, i:i+1])
            state = MeshDeviceRuntimeWorkloadState(f"w{i}", compiled)
            action = next(action for action in compiled.main_actions if action.kernel_id == "kernel.0")
            states.append(state)
            materializer.submit_action(action, state)
        before = deepcopy(context.local_cache_vacancy)
        original = materializer._build_scheduled_kernel
        calls = []
        def fail_second(*args, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                raise ValueError("second builder failed")
            return original(*args, **kwargs)
        materializer.scheduler._set_kernel_builder(fail_second)
        with self.assertRaisesRegex(ValueError, "second builder"):
            materializer.schedule_actions()
        self.assertEqual(context.local_cache_vacancy, before)
        self.assertTrue(all(context.ccg_kernel_vacancy.values()))
        self.assertFalse(materializer.scheduler._prepared_kernels)
        self.assertFalse(materializer.scheduler._kernel_prefetch_plans)
        self.assertTrue(all(not stats.is_placed for state in states for stats in state.compiled_workload.tensor_stats_map.values()))
        materializer.scheduler._set_kernel_builder(original)
        _, tokens = materializer.schedule_actions()
        self.assertEqual(len(tokens), 2)


if __name__ == "__main__":
    unittest.main()
