"""Public runtime interface and observable workload/kernel state.

Tensor placement, executable binding, and kernel materialization live in
runtime_utils and are shared by all scheduler implementations.
"""

import enum
import heapq
from abc import ABC
from typing import Callable

from neuromta.framework.logger import logger
from neuromta.system.hardware.base_accelerator import HostJob
from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorRuntimeContext
from neuromta.system.software.utils import runtime_utils
from neuromta.system.software.utils.compiler import (
    MeshDeviceCompiledWorkload, MeshDeviceCompiledAction, MeshDeviceActionType,
    MeshDeviceCompiledTensorStats,
)
from neuromta.system.software.utils.descriptor import (
    MeshDeviceDescriptor, MeshTensorDescriptor, MeshTensorType,
)
from neuromta.system.software.utils.scheduler import (
    MeshDeviceScheduler, MeshSchedulingDomain, MeshWorkloadSchedulingHint,
)


__all__ = [
    "MeshDeviceRuntimeWorkloadState",
    "MeshKernelState",
    "MeshDeviceRuntime",
]


class MeshKernelState(enum.Enum):
    WAITING = "WAITING"
    READY = "READY"
    PLACED = "PLACED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    ABORTED = "ABORTED"


class MeshDeviceRuntimeWorkloadState:
    SUSPENDED       = 0     # STATE: The workload is suspended and should be warmed up before execution
    ACTION_WAIT     = 2     # STATE: The workload is scheduled (resolved all the dependencies) and is waiting for the next action to be executed
    ACTION_RUNNING  = 3     # STATE: The workload is currently executing an action on the device (cursor is pointing to the current action)
    COMPLETED       = 4     # STATE: The workload has completed all its actions and is finished executing
    ABORTING        = 5
    ABORTED         = 6

    def __init__(
        self,
        workload_id: str,
        compiled_workload: MeshDeviceCompiledWorkload,
        arrival_cycle: int = 0,
        dependent_workload_ids: tuple[str, ...] = (),
        scheduling_hint: MeshWorkloadSchedulingHint = None,
        domain_id: str | None = None,
        slo_cycles: int | None = None,
        dependency_mode: str = "success",
    ):
        self._workload_id = workload_id
        self._compiled_workload = compiled_workload

        self._arrival_cycle = arrival_cycle
        self._dependent_workload_ids = dependent_workload_ids
        self._scheduling_hint = scheduling_hint
        self._domain_id = domain_id
        self._slo_cycles = slo_cycles
        self._deadline_cycle = None if slo_cycles is None else arrival_cycle + slo_cycles
        self._dependency_mode = dependency_mode
        self._dependency_release_cycle = None
        self._violation_cycle = None
        self._termination_cycle = None
        self._status = None

        self._state: int = MeshDeviceRuntimeWorkloadState.SUSPENDED
        self._cursor = 0
        self._kernel_log: list[runtime_utils._MeshRuntimeKernelInvocation] = []
        self._completion_cycle = 0

    def finalize_warmup(self):
        self._state = MeshDeviceRuntimeWorkloadState.ACTION_WAIT
        self._cursor = 0
        return self

    def issue_current_actions(self) -> list[MeshDeviceCompiledAction]:
        if self._state != MeshDeviceRuntimeWorkloadState.ACTION_WAIT:
            raise RuntimeError(f"Cannot issue actions for workload '{self._workload_id}' in state '{self._state}'.")

        actions: list[MeshDeviceCompiledAction] = []

        while self._cursor < len(self._compiled_workload.main_actions):
            action = self._compiled_workload.main_actions[self._cursor]
            actions.append(action)
            self._cursor += 1

            if action.action_type == MeshDeviceActionType.RUN_KERNEL:
                break  # Stop issuing actions after a RUN_KERNEL action

        self._state = MeshDeviceRuntimeWorkloadState.ACTION_RUNNING

        return actions

    def commit_current_actions(self):
        if self._state != MeshDeviceRuntimeWorkloadState.ACTION_RUNNING:
            raise RuntimeError(f"Cannot commit actions for workload '{self._workload_id}' in state '{self._state}'.")

        if self._cursor >= len(self._compiled_workload.main_actions):
            self._state = MeshDeviceRuntimeWorkloadState.COMPLETED
        else:
            self._state = MeshDeviceRuntimeWorkloadState.ACTION_WAIT

        return self

    def clear(self):
        self._state = MeshDeviceRuntimeWorkloadState.SUSPENDED
        self._cursor = 0
        return self

    @property
    def workload_id(self) -> str:                               return self._workload_id
    @property
    def compiled_workload(self) -> MeshDeviceCompiledWorkload:  return self._compiled_workload
    @property
    def arrival_cycle(self) -> int:                             return self._arrival_cycle
    @property
    def dependent_workload_ids(self) -> tuple[str, ...]:        return self._dependent_workload_ids
    @property
    def scheduling_hint(self) -> MeshWorkloadSchedulingHint:    return self._scheduling_hint
    @property
    def domain_id(self) -> str | None:                          return self._domain_id
    @property
    def state(self) -> str:                 return self._state
    @property
    def cursor(self) -> int:                return self._cursor
    @property
    def kernel_log(self) -> tuple[runtime_utils._MeshRuntimeKernelInvocation, ...]: return tuple(self._kernel_log)
    @property
    def start_cycle(self) -> int | None: return self._kernel_log[0].start_cycle if self._kernel_log else None
    @property
    def completion_cycle(self) -> int: return self._completion_cycle
    @property
    def is_suspended(self) -> bool:         return self._state == self.SUSPENDED
    @property
    def is_action_wait(self) -> bool:       return self._state == self.ACTION_WAIT
    @property
    def is_action_running(self) -> bool:    return self._state == self.ACTION_RUNNING
    @property
    def is_completed(self) -> bool:         return self._state == self.COMPLETED
    @property
    def is_terminal(self) -> bool:          return self._state in (self.COMPLETED, self.ABORTED)
    @property
    def is_aborting(self) -> bool:          return self._state == self.ABORTING
    @property
    def slo_cycles(self):                   return self._slo_cycles
    @property
    def deadline_cycle(self):               return self._deadline_cycle
    @property
    def dependency_mode(self):              return self._dependency_mode
    @property
    def dependency_release_cycle(self):     return self._dependency_release_cycle
    @property
    def violation_cycle(self):              return self._violation_cycle
    @property
    def termination_cycle(self):            return self._termination_cycle
    @property
    def status(self):                       return self._status


class MeshDeviceRuntime(ABC):
    """
    Introduction
    ------------
    TBD
    """

    def __init__(
        self,
        device_desc: MeshDeviceDescriptor | MeshAccelerator,
        kernel_materializer: 'runtime_utils.MeshDeviceRuntimeKernelMaterialzer' = None,
        scheduler: MeshDeviceScheduler = None,
        enable_debug_log: bool = False,
        prefetch_cache_reserve_ratio: float = 0.0,
    ):
        if isinstance(device_desc, MeshAccelerator):
            self._device = device_desc
            self._device_desc = MeshDeviceDescriptor(device_desc)
            self._device_rt_context = MeshAcceleratorRuntimeContext(self._device)
        elif isinstance(device_desc, MeshDeviceDescriptor):
            self._device_desc = device_desc
            self._device = device_desc.device
            self._device_rt_context = MeshAcceleratorRuntimeContext(self._device)
        else:
            raise TypeError(f"Expected MeshDeviceDescriptor or MeshAccelerator, got {type(device_desc).__name__}")

        if kernel_materializer is None:
            self.kernel_materializer = runtime_utils.MeshDeviceRuntimeKernelMaterialzer(scheduler=scheduler)
        elif isinstance(kernel_materializer, runtime_utils.MeshDeviceRuntimeKernelMaterialzer):
            if scheduler is not None:
                raise ValueError("scheduler cannot be provided with kernel_materializer.")
            self.kernel_materializer = kernel_materializer
        else:
            raise TypeError(f"Expected MeshDeviceRuntimeKernelMaterialzer, got {type(kernel_materializer).__name__}.")

        self.kernel_materializer.register_context(
            self._device_rt_context, prefetch_cache_reserve_ratio=prefetch_cache_reserve_ratio)
        self._device_domain = MeshSchedulingDomain("device", self._device.get_ccg_tile_mesh(), tuple(self._device_rt_context.dma_tile_ids))

        self._enable_debug_log = enable_debug_log

        self._workload_states: dict[str, MeshDeviceRuntimeWorkloadState] = {}
        self._persistent_state_placements: dict[str, MeshDeviceCompiledTensorStats] = {}
        self._resident_weight_placements: dict[tuple, MeshDeviceCompiledTensorStats] = {}
        self._resident_weight_users: dict[tuple, set[MeshDeviceCompiledWorkload]] = {}
        self._resident_weight_bindings: dict[MeshDeviceCompiledWorkload, set[tuple]] = {}
        self.kernel_materializer._persistent_state_placements = self._persistent_state_placements
        self.kernel_materializer._resident_weight_placements = self._resident_weight_placements
        self.kernel_materializer._resident_weight_users = self._resident_weight_users
        self.kernel_materializer._resident_weight_bindings = self._resident_weight_bindings
        self._decision_log: list[dict] = []
        self._running_kernel_ids: set[str] = set()
        self._dispatched_workload_ids: set[str] = set()
        self._reset_policy_state()
        self._action_post_hooks: dict[MeshDeviceActionType, list[Callable[[MeshDeviceCompiledAction], None]]] = {
            MeshDeviceActionType.PLACE_TENSOR: [],
            MeshDeviceActionType.RUN_KERNEL: [],
        }

    ###########################################################################
    # Public Runtime Interface
    ###########################################################################

    def get_compilation_domain(self, domain_id: str | None) -> MeshSchedulingDomain | None:
        """Return a known domain for offline sizing; None uses the device."""
        return None

    def submit(
        self,
        compiled_workload: MeshDeviceCompiledWorkload,
        arrival_cycle: int = 0,
        workload_id: str = None,
        dependent_workload_ids: tuple[str, ...] = (),
        scheduling_hint: MeshWorkloadSchedulingHint = None,
        warmup: bool = False,
        domain_id: str | None = None,
        slo_cycles: int | None = None,
        dependency_mode: str = "success",
    ) -> str:
        if isinstance(arrival_cycle, bool) or not isinstance(arrival_cycle, int) or arrival_cycle < 0:
            raise ValueError("arrival_cycle must be a nonnegative integer.")
        if slo_cycles is not None and (isinstance(slo_cycles, bool) or not isinstance(slo_cycles, int) or slo_cycles <= 0):
            raise ValueError("slo_cycles must be a positive integer or None.")
        if dependency_mode not in ("success", "terminal"):
            raise ValueError("dependency_mode must be success or terminal.")
        if any(not stats.has_compiled_plan for stats in compiled_workload.kernel_stats_map.values()):
            raise ValueError("Workload has graph-only kernels; compile/finalize with a device target before submit().")
        if workload_id is None:
            _cnt = 0
            while f"workload_{_cnt}" in self._workload_states:
                _cnt += 1
            workload_id = f"workload_{_cnt}"
        if workload_id in self._workload_states:
            raise ValueError(f"Workload ID '{workload_id}' is already registered.")
        if workload_id in dependent_workload_ids or len(set(dependent_workload_ids)) != len(dependent_workload_ids):
            raise ValueError("Request dependencies must be unique and exclude the request itself.")

        self._workload_states[workload_id] = MeshDeviceRuntimeWorkloadState(
            workload_id=workload_id,
            compiled_workload=compiled_workload,
            arrival_cycle=arrival_cycle,
            dependent_workload_ids=dependent_workload_ids,
            scheduling_hint=scheduling_hint,
            domain_id=domain_id,
            slo_cycles=slo_cycles,
            dependency_mode=dependency_mode,
        )

        if warmup:
            self.warmup(workload_id)

        return workload_id

    def warmup(self, *workload_ids: str):
        for workload_id in workload_ids:
            workload_state = self._workload_states.get(workload_id)
            if workload_state is None:
                raise ValueError(f"Workload ID '{workload_id}' not found in runtime workload states.")
            domain = self._get_scheduling_domain(workload_state)
            for action in workload_state.compiled_workload.warmup_actions:
                if action.action_type != MeshDeviceActionType.PLACE_TENSOR:
                    raise RuntimeError("Warmup actions must contain only tensor placements.")
                if not self.kernel_materializer.place_tensor(workload_state, action.tensor_id, dma_ids=list(domain.dma_ids), ccg_ids=domain.ccg_tile_mesh.flatten().tolist()):
                    raise RuntimeError(f"Failed to place tensor '{action.tensor_id}' during warmup for workload '{workload_id}'.")
                self._get_action_post_hook()(self.kernel_materializer.Token.done(action, workload_state))
            workload_state.finalize_warmup()
        return self

    def reserve_state(self, states) -> dict[str, MeshDeviceCompiledTensorStats]:
        descriptors = (states,) if isinstance(states, MeshTensorDescriptor) else tuple(states)
        selected = {}
        for descriptor in descriptors:
            if not isinstance(descriptor, MeshTensorDescriptor) or not descriptor.is_persistent:
                raise TypeError("states must contain persistent MeshTensorDescriptor objects.")
            state_id = descriptor.storage_desc.persistent_state_id
            placement = self._persistent_state_placements.get(state_id)
            if placement is None:
                placement = MeshDeviceCompiledTensorStats(descriptor.storage_desc)
                if not self.kernel_materializer.place_tensor_stats(placement):
                    raise RuntimeError(f"Failed to reserve persistent state '{state_id}'.")
                self._persistent_state_placements[state_id] = placement
            selected[state_id] = placement
        return selected

    def deallocate_state(self, states=None) -> int:
        if states is None:
            state_ids = tuple(self._persistent_state_placements)
        else:
            items = (states,) if isinstance(states, (str, MeshTensorDescriptor)) else tuple(states)
            state_ids = tuple(item if isinstance(item, str) else item.storage_desc.persistent_state_id for item in items)
        active = [state.workload_id for state in self._workload_states.values() if not state.is_terminal and any(stats.tensor_desc.storage_desc.persistent_state_id in state_ids for stats in state.compiled_workload.tensor_stats_map.values())]
        if active:
            raise RuntimeError(f"Cannot deallocate persistent state used by incomplete workloads: {active}")
        released = 0
        for state_id in state_ids:
            placement = self._persistent_state_placements.pop(state_id, None)
            if placement is not None:
                self.kernel_materializer.release_tensor_stats(placement)
                released += 1
        return released

    def deallocate_weights(self, compiled_workload: MeshDeviceCompiledWorkload=None) -> int:
        if compiled_workload is not None and not isinstance(compiled_workload, MeshDeviceCompiledWorkload):
            raise TypeError(f"Expected MeshDeviceCompiledWorkload, got {type(compiled_workload).__name__}.")
        targets = (compiled_workload,) if compiled_workload is not None else tuple(dict.fromkeys(state.compiled_workload for state in self._workload_states.values()))
        active = [state.workload_id for state in self._workload_states.values() if state.compiled_workload in targets and not state.is_terminal]
        if active:
            raise RuntimeError(f"Cannot deallocate weights used by incomplete workloads: {active}")
        released = 0
        for workload in targets:
            for stats in workload.tensor_stats_map.values():
                if stats.tensor_desc.tensor_type == MeshTensorType.WEIGHT:
                    self.kernel_materializer.scheduler._tensor_address_cache.pop(stats.tensor_desc, None)
                    stats.unplace()
            for key in self._resident_weight_bindings.pop(workload, set()):
                users = self._resident_weight_users.get(key)
                if users is None:
                    continue
                users.discard(workload)
                if users:
                    continue
                self._resident_weight_users.pop(key)
                placement = self._resident_weight_placements.pop(key)
                self.kernel_materializer.release_tensor_stats(placement)
                released += 1
        return released

    @property
    def persistent_state_placements(self) -> dict[str, MeshDeviceCompiledTensorStats]:
        return dict(self._persistent_state_placements)

    @property
    def workloads(self) -> tuple[MeshDeviceRuntimeWorkloadState, ...]:
        return tuple(self._workload_states.values())

    def run(self, collect_jobs: bool = True, progress_callback: Callable[[int, int], None] | None = None, progress_interval: int = 1000) -> list[HostJob] | int:
        if progress_interval <= 0:
            raise ValueError("progress_interval must be positive.")
        jobs: list[HostJob] = []
        dispatched_job_count = 0
        completed_job_count = 0
        completion_events: list[runtime_utils.MeshDeviceRuntimeKernelMaterialzer.Token] = []

        states = self._workload_states
        dependents = runtime_utils.runtime_dependencies(states)
        arrivals = [(state.arrival_cycle, i, key) for i, (key, state) in enumerate(states.items()) if state.is_suspended]
        deadlines = [(state.deadline_cycle, i, key) for i, (key, state) in enumerate(states.items()) if state.deadline_cycle is not None and not state.is_terminal]
        heapq.heapify(arrivals)
        heapq.heapify(deadlines)
        arrived, running_tokens = {}, {}

        while not all(state.is_terminal for state in states.values()):
            # Failed requests keep their ownership until issued Commands/RPCs drain.
            for key, token in tuple(running_tokens.items()):
                state = token.workload_state
                if state.is_aborting and token.host_job.is_terminated:
                    token.kernel_invocation.start_cycle = token.host_job.actual_start
                    token.kernel_invocation.completion_cycle = self._device.timestamp
                    token.kernel_invocation.state = MeshKernelState.ABORTED
                    self.kernel_materializer.release_kernel(state, token.action.kernel_id)
                    self._running_kernel_ids.discard(token.kernel_invocation.execution_id)
                    self.kernel_materializer.scheduler.on_kernel_terminated(key, token.action.kernel_id, self._device.timestamp)
                    del running_tokens[key]
                    runtime_utils.finish_aborted_workload(self, state, self._device.timestamp)
                    runtime_utils.release_request_dependencies(state, states, dependents, self._device.timestamp)

            while deadlines and deadlines[0][0] <= self._device.timestamp:
                deadline, _, key = heapq.heappop(deadlines)
                state = states[key]
                if state.is_terminal:
                    continue
                state._violation_cycle = deadline
                state._status = "SLO_VIOLATED"
                state._state = state.ABORTING
                self.kernel_materializer._submitted_actions[:] = [item for item in self.kernel_materializer._submitted_actions if item[1] is not state]
                token = running_tokens.get(key)
                if token is not None:
                    token.host_job.request_termination()
                else:
                    runtime_utils.finish_aborted_workload(self, state, self._device.timestamp)
                    runtime_utils.release_request_dependencies(state, states, dependents, self._device.timestamp)

            while arrivals and arrivals[0][0] <= self._device.timestamp:
                _, _, key = heapq.heappop(arrivals)
                arrived[key] = None
            for workload_id in tuple(arrived):
                workload_state = states[workload_id]
                if not workload_state.is_suspended:
                    arrived.pop(workload_id)
                    continue
                parents = [states[key] for key in workload_state.dependent_workload_ids]
                if (workload_state.dependency_mode == "success" and all(parent.is_terminal for parent in parents)
                        and any(not parent.is_completed for parent in parents)):
                    workload_state._status = "DEPENDENCY_FAILED"
                    runtime_utils.finish_aborted_workload(self, workload_state, self._device.timestamp)
                    runtime_utils.release_request_dependencies(workload_state, states, dependents, self._device.timestamp)
                    continue
                dependencies_ready = (all(parent.dependency_release_cycle is not None for parent in parents)
                                      if workload_state.dependency_mode == "terminal" else all(parent.is_completed for parent in parents))
                if dependencies_ready:
                    try:
                        self.warmup(workload_id)
                    except RuntimeError as error:
                        raise RuntimeError(f"Failed to warmup workload '{workload_id}' at timestamp '{self._device.timestamp}': {error}") from error

            ready_states = tuple(workload_state for workload_state in self._workload_states.values() if workload_state.is_action_wait)
            for workload_state in self._select_dispatchable_workloads(ready_states):
                domain = self._get_scheduling_domain(workload_state)
                for action in workload_state.issue_current_actions():
                    self.kernel_materializer.submit_action(action, workload_state, domain)

            tensor_tokens, kernel_tokens = self.kernel_materializer.schedule_actions(tuple(sorted(self._running_kernel_ids)))

            for token in tensor_tokens:
                self._get_action_post_hook()(token)

            for token in kernel_tokens:
                if not token.is_run_sim:
                    continue
                kernel_stats = token.workload_state.compiled_workload.get_kernel_stats(token.action.kernel_id)
                memory_bank_ids = tuple(dict.fromkeys(bank.owner_id for tensor in kernel_stats.kernel_desc.input_tensors for bank in token.workload_state.compiled_workload.get_tensor_stats(tensor).tile_placement.iter_allocations()))
                execution_id = f"{token.workload_state.workload_id}/{token.workload_state.cursor}/{token.action.kernel_id}"
                placement = runtime_utils._MeshKernelPlacementSnapshot(
                    kernel_stats.ccg_tile_mesh.copy(), memory_bank_ids)
                token.kernel_invocation = runtime_utils._MeshRuntimeKernelInvocation(
                    execution_id, kernel_stats, placement, self._device.timestamp,
                    state=MeshKernelState.RUNNING)
                token.workload_state._kernel_log.append(token.kernel_invocation)
                token.host_job.add_commit_hook(lambda _, token=token: completion_events.append(token))
                if token.workload_state.slo_cycles is not None:
                    token.host_job.enable_termination()
                running_tokens[token.workload_state.workload_id] = token
                token.host_job.dispatch()
                self.kernel_materializer.scheduler.on_kernel_dispatched(
                    token.workload_state.workload_id, token.action.kernel_id,
                    execution_id)
                self._running_kernel_ids.add(execution_id)
                if token.workload_state.workload_id not in self._dispatched_workload_ids:
                    self._dispatched_workload_ids.add(token.workload_state.workload_id)
                    self._on_workload_dispatched(token.workload_state)
                dispatched_job_count += 1
                if collect_jobs:
                    jobs.append(token.host_job)

            metadata = self.kernel_materializer.scheduler.decision_metadata
            if kernel_tokens or metadata.get("resizing"):
                self._decision_log.append({
                    "cycle": self._device.timestamp,
                    "benefit": metadata.get("benefit", 0.0),
                    "kernels": tuple(token.kernel_invocation.execution_id for token in kernel_tokens),
                    "core_meshes": tuple(token.kernel_invocation.placement.core_mesh.copy() for token in kernel_tokens),
                    "memory_banks": tuple(token.kernel_invocation.placement.memory_bank_ids for token in kernel_tokens),
                    "scheduler": self.kernel_materializer.scheduler.name,
                    "resizing": {key: dict(value) for key, value in metadata.get("resizing", {}).items()},
                })

            if all(state.is_terminal for state in states.values()):
                break
            while deadlines and states[deadlines[0][2]].is_terminal:
                heapq.heappop(deadlines)
            future = ([arrivals[0][0]] if arrivals else []) + ([deadlines[0][0]] if deadlines else [])
            next_event = min(future) if future else None
            self._device.host_run_until(
                stop_condition=lambda: bool(completion_events) or any(
                    token.workload_state.is_aborting and token.host_job.is_terminated for token in running_tokens.values()),
                max_timestamp=next_event)

            if completion_events:
                completed_events, completion_events = completion_events, []
                for token in completed_events:
                    workload_state = token.workload_state
                    if workload_state.is_aborting:
                        continue
                    running_tokens.pop(workload_state.workload_id, None)
                    token.kernel_invocation.start_cycle = token.host_job.actual_start
                    token.kernel_invocation.completion_cycle = self._device.timestamp
                    token.kernel_invocation.state = MeshKernelState.COMPLETED
                    self._running_kernel_ids.discard(token.kernel_invocation.execution_id)
                    self._get_action_post_hook()(token)
                    self.kernel_materializer.release_kernel(workload_state, token.action.kernel_id)
                    for tensor_id in token.action.release_tensor_ids:
                        self.kernel_materializer.release_tensor(workload_state, tensor_id)
                    workload_state.commit_current_actions()
                    completed_job_count += 1
                    if progress_callback is not None and completed_job_count % progress_interval == 0:
                        progress_callback(completed_job_count, self._device.timestamp)
                    self.kernel_materializer.scheduler.on_complete(workload_state.workload_id, token.action.kernel_id, self._device.timestamp)
                    if workload_state.is_completed:
                        workload_state._completion_cycle = self._device.timestamp
                        workload_state._termination_cycle = self._device.timestamp
                        workload_state._status = "COMPLETED"
                        runtime_utils.release_request_dependencies(workload_state, states, dependents, self._device.timestamp)
                        self.kernel_materializer.scheduler.on_workload_complete(workload_state.workload_id, self._device.timestamp)
                        self.kernel_materializer.release_workload_bindings(workload_state.compiled_workload)
                        self._on_workload_completed(workload_state)
            elif next_event is None and not self._running_kernel_ids and not all(state.is_terminal for state in states.values()):
                raise RuntimeError("Runtime reached a deadlock with incomplete workloads.")

        return jobs if collect_jobs else dispatched_job_count

    def _reset_policy_state(self) -> None:
        return None

    def _select_dispatchable_workloads(self, ready_states: tuple[MeshDeviceRuntimeWorkloadState, ...]) -> tuple[MeshDeviceRuntimeWorkloadState, ...]:
        return ready_states

    def _get_scheduling_domain(self, workload_state: MeshDeviceRuntimeWorkloadState) -> MeshSchedulingDomain:
        if workload_state.domain_id not in (None, self._device_domain.domain_id):
            raise ValueError(f"Unknown scheduling domain '{workload_state.domain_id}'.")
        return self._device_domain

    def _on_workload_dispatched(self, workload_state: MeshDeviceRuntimeWorkloadState) -> None:
        return None

    def _on_workload_completed(self, workload_state: MeshDeviceRuntimeWorkloadState) -> None:
        return None

    def _on_workload_terminated(self, workload_state):
        return None

    def _get_action_post_hook(self) -> 'Callable[[runtime_utils.MeshDeviceRuntimeKernelMaterialzer.Token], None]':
        def hook(token: runtime_utils.MeshDeviceRuntimeKernelMaterialzer.Token):
            action = token.action
            _hs = self._action_post_hooks.get(action.action_type, [])

            for _h in _hs:
                _h(token)

            if self._enable_debug_log:
                _action_repr = f"{action.action_type.name}({action.kernel_id if action.action_type == MeshDeviceActionType.RUN_KERNEL else action.tensor_id if action.action_type == MeshDeviceActionType.PLACE_TENSOR else 'N/A'})"
                _action_details = ""
                if action.action_type == MeshDeviceActionType.PLACE_TENSOR:
                    _tensor_stats = token.workload_state.compiled_workload.get_tensor_stats(action.tensor_id)
                    _action_details = f"tensor_id: {action.tensor_id:<12s} | {_tensor_stats.__repr__()}"
                elif action.action_type == MeshDeviceActionType.RUN_KERNEL:
                    _kernel_stats = token.workload_state.compiled_workload.get_kernel_stats(action.kernel_id)
                    _action_details = f"kernel_id: {action.kernel_id:<12s} | {_kernel_stats.__repr__()}"
                logger.debug(f"timestamp: {self._device.timestamp:<10d} | action: {_action_repr:<24s} | {_action_details}")

        return hook

    @property
    def decision_log(self) -> tuple[dict, ...]:
        return tuple(dict(record) for record in self._decision_log)

    def get_workload(self, workload_id: str) -> MeshDeviceRuntimeWorkloadState:
        if workload_id not in self._workload_states:
            raise ValueError(f"Workload ID '{workload_id}' not found in runtime workload states.")
        return self._workload_states[workload_id]
