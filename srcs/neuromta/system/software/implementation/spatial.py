"""Spatial V4 compiler, physical-pressure scheduler, and shared runtime."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

from neuromta.system.software.implementation._common import (
    MeshFCFSScheduler, MeshFRFCFSScheduler, MeshRoundRobinScheduler,
)
from neuromta.system.software.utils.compiler import MeshDeviceCompiler
from neuromta.system.software.utils.compiler_lib import SIZING_POLICIES
from neuromta.system.software.utils.runtime import MeshDeviceRuntime
from .spatial_utils import (
    SpatialContribution, SpatialPressureLedger, SpatialResourceSpec,
    commit_spatial_plan, generate_spatial_schedule, iter_spatial_mesh_shapes,
)
from neuromta.system.software.utils.scheduler import (
    MeshDeviceScheduler, MeshPlanCandidate, MeshSchedulingContext,
    MeshSchedulingDomain,
)


__all__ = [
    "SpatialCompiler", "SpatialScheduler", "SpatialRuntime",
    "SpatialPolicy", "SpatialWeights",
    "MeshFCFSScheduler", "MeshFRFCFSScheduler", "MeshRoundRobinScheduler",
]


@dataclass(frozen=True)
class SpatialWeights:
    """Independent NoC pressure and input-bank locality coefficients."""

    noc: float = 1.0
    locality: float = 1.0

    def __post_init__(self) -> None:
        for name in ("noc", "locality"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f"The {name} weight must be a finite nonnegative number.")


@dataclass(frozen=True)
class SpatialPolicy:
    """Ready scan limit and weights; capacity uses a one-second reference."""

    max_ready_kernels: int = 16
    weights: SpatialWeights = SpatialWeights()

    def __post_init__(self) -> None:
        for name in ("max_ready_kernels",):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if not isinstance(self.weights, SpatialWeights):
            raise TypeError("weights must be SpatialWeights.")


class SpatialCompiler(MeshDeviceCompiler):
    """Use the shared sizing default unless an offline policy is specified."""

    def __init__(self, enable_fusion: bool = True, manual_ccg_tile_mesh=None,
                 *, sizing_policy: str | None = None, max_commands_per_chunk: int = 8):
        super().__init__(enable_fusion=enable_fusion,
                         manual_ccg_tile_mesh=manual_ccg_tile_mesh,
                         max_commands_per_chunk=max_commands_per_chunk)
        if sizing_policy is not None and sizing_policy not in SIZING_POLICIES:
            raise ValueError(f"sizing_policy must be one of {SIZING_POLICIES}.")
        self.sizing_policy = sizing_policy

    def _select_kernel_mapping(self, kernel_desc, compile_target, manual_shape):
        # Called once per final descriptor after kernel fusion.
        return super()._select_kernel_mapping(
            kernel_desc, compile_target, manual_shape,
            sizing_policy=self.sizing_policy)


class SpatialScheduler(MeshDeviceScheduler):
    """Place a ready subset with quota-based shrinking and aging protection.

    Sharing uses original ready/running demands and whole-domain capacity.
    ``resize_threshold`` is the minimum retained fraction when resizing is on.
    Disabling resizing preserves compiler area, including under free-space pressure.
    Running kernels and experimental manual placements retain their meshes.
    """

    def __init__(self, policy: MeshDeviceScheduler | SpatialPolicy | None = None,
                 starvation_cycles: int | None = 200_000,
                 candidate_window: int | None = None, decision_hook=None,
                 *, spatial_policy: SpatialPolicy | None = None,
                 resize_for_ready_kernels: bool = True,
                 resize_threshold: float = 0.5):
        if not isinstance(resize_for_ready_kernels, bool):
            raise TypeError("resize_for_ready_kernels must be bool.")
        if (isinstance(resize_threshold, bool) or not isinstance(resize_threshold, (int, float))
                or not math.isfinite(resize_threshold) or not 0 < resize_threshold <= 1):
            raise ValueError("resize_threshold must be a finite number in (0, 1].")
        if isinstance(policy, SpatialPolicy):
            if spatial_policy is not None:
                raise ValueError("Specify SpatialPolicy only once.")
            spatial_policy, policy = policy, None
        if policy is not None and not isinstance(policy, MeshDeviceScheduler):
            raise TypeError("policy must be a MeshDeviceScheduler or SpatialPolicy.")
        if spatial_policy is None:
            spatial_policy = SpatialPolicy()
        if not isinstance(spatial_policy, SpatialPolicy):
            raise TypeError("spatial_policy must be SpatialPolicy.")
        if candidate_window is not None:
            spatial_policy = replace(spatial_policy,
                                     max_ready_kernels=candidate_window)
        super().__init__(starvation_cycles=starvation_cycles,
                         candidate_window=spatial_policy.max_ready_kernels,
                         decision_hook=decision_hook)
        self.policy = policy
        self.spatial_policy = spatial_policy
        self.resize_for_ready_kernels = resize_for_ready_kernels
        self.resize_threshold = float(resize_threshold)
        self.resize_policy = "bounded_area_shapes_strict_disable"
        self.admission_policy = "aging_guarded_bypass"
        self._runtime_context = None
        self.ledger: SpatialPressureLedger | None = None
        self._active_by_kernel: dict[tuple[str, str], str] = {}
        self._pending_contributions: dict[str, SpatialContribution] = {}
        # Pending/active execution -> (original scheduling domain, compiler count).
        # Keep the compiler weight even when the dispatched mesh was downsized.
        self._kernel_resize_demands: dict[str, tuple[tuple[int, ...], int]] = {}

    def bind_runtime_context(self, runtime_context) -> None:
        """Create the empty ledger from one physical device context."""
        if self._runtime_context is not None and self._runtime_context is not runtime_context:
            raise ValueError("A SpatialScheduler cannot serve two runtime contexts.")
        if self.ledger is None:
            self._runtime_context = runtime_context
            self.ledger = SpatialPressureLedger(
                SpatialResourceSpec.from_runtime(runtime_context),
                self.spatial_policy.weights)
            self.ledger.rebuild(runtime_context)

    def record_dispatched_kernel(self, workload_id: str, kernel_id: str,
                                 contribution: SpatialContribution) -> None:
        """Record physical demand only after the HostJob dispatch succeeds."""
        if self.ledger is None or self._runtime_context is None:
            raise RuntimeError("Bind a runtime context before recording dispatch.")
        key = (workload_id, kernel_id)
        if key in self._active_by_kernel:
            raise ValueError("A workload kernel is already active.")
        self.ledger.register_kernel(contribution, self._runtime_context)
        self._active_by_kernel[key] = contribution.execution_id

    def on_kernel_dispatched(self, workload_id: str, kernel_id: str,
                             execution_id: str) -> None:
        """Promote only a successfully dispatched HostJob to the active ledger."""
        contribution = self._pending_contributions[execution_id]
        self.record_dispatched_kernel(workload_id, kernel_id, contribution)
        del self._pending_contributions[execution_id]

    def snapshot_transaction_state(self):
        """Capture uncommitted V4 state and wrapped ordering-policy state."""
        return (dict(self._pending_contributions), dict(self._kernel_resize_demands),
                self.policy.snapshot_transaction_state()
                if self.policy is not None else None)

    def restore_transaction_state(self, snapshot) -> None:
        pending, resize_demands, policy_state = snapshot
        self._pending_contributions = dict(pending)
        self._kernel_resize_demands = dict(resize_demands)
        if self.policy is not None:
            self.policy.restore_transaction_state(policy_state)
        if self.ledger is not None:
            self.ledger.rebuild(self._runtime_context)

    def _retire_finished_transfers(self, cycle: int) -> None:
        if self.ledger is not None:
            self.ledger.retire_transfers(cycle, self._runtime_context)

    def reset(self) -> None:
        super().reset()
        self._active_by_kernel.clear()
        self._pending_contributions.clear()
        self._kernel_resize_demands.clear()
        if self._runtime_context is not None:
            self.ledger = SpatialPressureLedger(
                SpatialResourceSpec.from_runtime(self._runtime_context),
                self.spatial_policy.weights)
            self.ledger.rebuild(self._runtime_context)
        if self.policy is not None:
            self.policy.reset()

    def order_ready(self, context: MeshSchedulingContext) -> tuple[str, ...]:
        """Reuse policy ordering, then promote the established starvation anchor."""
        if self.policy is None:
            return super().order_ready(context)
        ordered = tuple(self.policy.order_ready(context))
        ready_ids = {info.execution_id for info in context.ready_kernels}
        if len(ordered) != len(ready_ids) or set(ordered) != ready_ids:
            raise ValueError("The ordering policy must return every ready kernel exactly once.")
        anchor = self._starvation_anchor(context)
        if anchor is not None:
            ordered = (anchor.execution_id,) + tuple(
                execution_id for execution_id in ordered
                if execution_id != anchor.execution_id)
        return ordered

    def _use_joint_planning(self) -> bool:
        return True

    def _allow_compiled_core_fallback(self) -> bool:
        return self.resize_for_ready_kernels

    def _compiled_shape_choices(self, kernel_stats, domain):
        """Validate preferred metadata; postpone domain fit to live placement."""
        if kernel_stats.fixed_core_count is None or kernel_stats.compiled_plan is None:
            raise ValueError("Spatial requires a device-targeted preferred shape and plan.")
        kernel_stats.validate_execution_shape(kernel_stats.preferred_ccg_mesh_shape)
        if kernel_stats.is_placed:
            mesh = kernel_stats.ccg_tile_mesh
            if tuple(mesh.shape) != kernel_stats.preferred_ccg_mesh_shape or not self._is_domain_submesh(mesh, domain):
                raise ValueError("Manual CCG placement violates compiler demand or domain.")
            kernel_stats.validate_execution_shape(tuple(mesh.shape))
        return (kernel_stats.preferred_ccg_mesh_shape,)

    def minimum_core_count(self, kernel_stats):
        """Preserve compiler area when resizing is off; otherwise apply its floor."""
        if not self.resize_for_ready_kernels:
            return kernel_stats.fixed_core_count
        return max(1, math.ceil(self.resize_threshold * kernel_stats.fixed_core_count))

    def _weighted_ready_targets(self, compiled_counts, capacity):
        """Return exact quota ratios; threshold floors may overcommit capacity."""
        weight = sum(compiled_counts)
        scale = min(capacity, weight)
        return tuple((max(math.ceil(self.resize_threshold * count) * weight,
                          count * scale), weight) for count in compiled_counts)

    def _ready_kernel_mappings(self, ordered_ids, action_map, runtime_context):
        """Freeze area-ranked rectangles once, using original active demands."""
        groups, mappings, running_weights = {}, {}, {}
        diagnostics = {}
        self._decision_metadata = {**self._decision_metadata, "resizing": diagnostics}
        if self.ledger is not None:
            default_domain = tuple(int(core) for core in self.ledger.spec.ccg_mesh.flat)
            for execution_id, contribution in self.ledger.active_kernels.items():
                domain_key, weight = self._kernel_resize_demands.get(
                    execution_id, (default_domain, len(contribution.owned_core_ids)))
                running_weights.setdefault(domain_key, []).append(weight)
        for execution_id in ordered_ids:
            action, state, domain, _ = action_map[execution_id]
            stats = state.compiled_workload.get_kernel_stats(action.kernel_id)
            self._compiled_shape_choices(stats, domain)
            key = tuple(int(core) for core in domain.ccg_tile_mesh.flat)
            groups.setdefault(key, []).append((execution_id, stats))

        for cores, entries in groups.items():
            capacity = sum(core >= 0 for core in cores)
            counts = tuple(stats.fixed_core_count for _, stats in entries)
            targets = (self._weighted_ready_targets(
                counts + tuple(running_weights.get(cores, ())), capacity)
                if self.resize_for_ready_kernels else tuple((count, 1) for count in counts))
            for (execution_id, stats), (numerator, denominator) in zip(entries, targets):
                minimum = self.minimum_core_count(stats)
                if stats.is_placed:
                    shapes = (stats.preferred_ccg_mesh_shape,)
                else:
                    shapes = tuple(iter_spatial_mesh_shapes(
                        stats.preferred_ccg_mesh_shape, minimum, stats.compiled_plan.mesh_bounds))
                    if not shapes:
                        raise ValueError("No threshold-compliant rectangle fits the compiled mesh bounds.")
                    # Round positive quotas to nearest, with exact halves rounded up.
                    rounded_quota = (2 * numerator + denominator) // (2 * denominator)
                    target = next((math.prod(shape) for shape in shapes
                                   if math.prod(shape) <= rounded_quota), math.prod(shapes[-1]))
                    # Keep every shape at the chosen area, including when quota rounding goes upward.
                    shapes = tuple(shape for shape in shapes if math.prod(shape) <= target)
                mappings[execution_id] = shapes
                diagnostics[execution_id] = {
                    "preferred_shape": stats.preferred_ccg_mesh_shape,
                    "compiled_core_count": stats.fixed_core_count,
                    "sharing_quota": numerator / denominator,
                    "minimum_core_count": minimum,
                    "search_start_count": math.prod(shapes[0]),
                    "actual_core_count": None,
                    "status": "not_examined",
                }
        return mappings

    def _on_action_scheduled(self, workload_id: str) -> None:
        if self.policy is not None:
            self.policy._on_action_scheduled(workload_id)

    def on_dispatch(self, context, candidate) -> None:
        if self.policy is not None:
            self.policy.on_dispatch(context, candidate)

    def on_complete(self, workload_id: str, kernel_id: str,
                    completion_cycle: int) -> None:
        self._retire_kernel(workload_id, kernel_id, completion_cycle)
        if self.policy is not None:
            self.policy.on_complete(workload_id, kernel_id, completion_cycle)

    def on_kernel_terminated(self, workload_id, kernel_id, cycle):
        self._retire_kernel(workload_id, kernel_id, cycle, aborted=True)
        if self.policy is not None:
            self.policy.on_kernel_terminated(workload_id, kernel_id, cycle)

    def _retire_kernel(self, workload_id, kernel_id, completion_cycle, *, aborted=False):
        """Remove this kernel's demand after the runtime releases its CCGs."""
        execution_id = self._active_by_kernel.pop((workload_id, kernel_id), None)
        if execution_id is not None:
            contribution = self.ledger.active_kernels[execution_id]
            transfer = contribution.post_completion_transfer
            retirement = None
            if not aborted and transfer is not None and self.ledger.spec.dma_writes_can_outlive_job:
                memory = self._runtime_context.device.mem_context
                services = tuple(service for service, amount in zip(
                    self.ledger.spec.dma_service_ids, transfer.dma_bytes)
                    if amount > 0)
                if services:
                    # The simulator reports service-level retirement. This
                    # conservatively covers the originating kernel's writes.
                    retirement = max(memory.outstanding_retirement_cycle(service)
                                     for service in services)
            self.ledger.retire_kernel(
                execution_id, self._runtime_context,
                completion_cycle=completion_cycle,
                transfer_retirement_cycle=retirement)
            self._kernel_resize_demands.pop(execution_id, None)
        self._retire_finished_transfers(completion_cycle)

    def on_workload_complete(self, workload_id: str,
                             completion_cycle: int) -> None:
        if self.policy is not None:
            self.policy.on_workload_complete(workload_id, completion_cycle)

    def on_workload_terminated(self, workload_id, cycle, status):
        super().on_workload_terminated(workload_id, cycle, status)
        # A pending contribution has not been published to the active ledger.
        prefix = f"{workload_id}/"
        for key in tuple(self._pending_contributions):
            if key.startswith(prefix):
                self._pending_contributions.pop(key, None)
                self._kernel_resize_demands.pop(key, None)
        if self.policy is not None:
            self.policy.on_workload_terminated(workload_id, cycle, status)

    def _schedule_joint_actions(self, runtime_context, context, ordered_ids,
                                action_map, persistent_state_placements):
        # The same empty or post-completion state feeds the upcoming search.
        self._decision_metadata.pop("resizing", None)
        self.bind_runtime_context(runtime_context)
        self._retire_finished_transfers(context.cycle)
        self.ledger.rebuild(runtime_context)
        for execution_id in ordered_ids[:self.spatial_policy.max_ready_kernels]:
            action, state, domain, _ = action_map[execution_id]
            stats = state.compiled_workload.get_kernel_stats(action.kernel_id)
            self._compiled_shape_choices(stats, domain)
        if not ordered_ids:
            return [], []
        anchor = self._starvation_anchor(context)
        plan = generate_spatial_schedule(
            ordered_ids, action_map, runtime_context,
            persistent_state_placements, self.ledger, self.spatial_policy,
            scheduler=self,
            protected_execution_id=anchor.execution_id if anchor is not None else None)
        # Window-excluded work remains pending without generating its mappings.
        diagnostics = self._decision_metadata["resizing"]
        for info in context.ready_kernels:
            details = diagnostics.setdefault(info.execution_id, {"status": "not_examined"})
            details.update(waiting_cycles=info.waiting_cycles,
                           protected=anchor is not None and info.execution_id == anchor.execution_id)
        selected_ids = tuple(execution_id for execution_id, _ in plan)
        if any(execution_id in self._pending_contributions
               for execution_id in selected_ids):
            raise RuntimeError("A provisional kernel is already awaiting dispatch.")
        if plan and not commit_spatial_plan(
                plan, action_map, runtime_context,
                persistent_state_placements, self):
            for execution_id in selected_ids:
                self._decision_metadata["resizing"][execution_id].update(
                    actual_core_count=None, status="commit_conflict")
            plan = ()
            selected_ids = ()
        scheduled = []
        for execution_id, mapped in plan:
            action, state, domain, key = action_map[execution_id]
            self._pending_contributions[execution_id] = mapped.contribution
            self._kernel_resize_demands[execution_id] = (
                tuple(int(core) for core in domain.ccg_tile_mesh.flat),
                state.compiled_workload.get_kernel_stats(action.kernel_id).fixed_core_count)
            scheduled.append((action, state))
            self._ready_cycles.pop(key, None)
            self._submission_indices.pop(key, None)
            self._on_action_scheduled(state.workload_id)
        selected_set = set(selected_ids)
        self._decision_metadata["selected_kernel_ids"] = selected_ids
        suspended = [(action_map[execution_id][0], action_map[execution_id][1],
                      action_map[execution_id][2])
                     for execution_id in ordered_ids if execution_id not in selected_set]
        if plan:
            candidate = MeshPlanCandidate(
                plan_id=0, kernel_ids=selected_ids,
                workload_ids=tuple(state.workload_id for _, state in scheduled),
                makespan_cycles=0, sequential_cycles=0,
                utilization=sum(mapped.mesh.size for _, mapped in plan)
                            / len(runtime_context.ccg_tile_ids),
                benefit=0.0, peak_dma_utilization=0.0,
                placements=tuple(mapped for _, mapped in plan))
            self.on_dispatch(context, candidate)
        return scheduled, suspended


class SpatialRuntime(MeshDeviceRuntime):
    """Use the shared runtime with the V4 scheduler adapter."""

    def __init__(self, device_desc, kernel_materializer=None, scheduler=None,
                 enable_debug_log=False, prefetch_cache_reserve_ratio=0.0):
        effective_scheduler = None
        if kernel_materializer is None:
            if isinstance(scheduler, SpatialScheduler):
                effective_scheduler = scheduler
            elif isinstance(scheduler, (MeshDeviceScheduler, SpatialPolicy)) or scheduler is None:
                effective_scheduler = SpatialScheduler(
                    policy=scheduler,
                    starvation_cycles=(scheduler.starvation_cycles
                                       if isinstance(scheduler, MeshDeviceScheduler)
                                       else 200_000),
                    candidate_window=(scheduler.candidate_window
                                      if isinstance(scheduler, MeshDeviceScheduler)
                                      else None))
            else:
                raise TypeError("scheduler must be a MeshDeviceScheduler or SpatialPolicy.")
        super().__init__(device_desc, kernel_materializer=kernel_materializer,
                         scheduler=effective_scheduler,
                         enable_debug_log=enable_debug_log,
                         prefetch_cache_reserve_ratio=prefetch_cache_reserve_ratio)
        if isinstance(self.kernel_materializer.scheduler, SpatialScheduler):
            self.kernel_materializer.scheduler.bind_runtime_context(
                self._device_rt_context)
