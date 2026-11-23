import math
import random
from typing import Any, Callable

from neuromta.framework import *
from neuromta.component.companions.booksim import BookSim2Config, pybooksim2, PYBOOKSIM2_AVAILABLE


__all__ = [
    "IcntConfig",
    "IcntContext",
    "IcntSimulator",
    "ICNT_CHANNEL_MODE_UNIDIRECTIONAL",
    "ICNT_CHANNEL_MODE_BIDIRECTIONAL_SHARED",
]


ICNT_CHANNEL_MODE_UNIDIRECTIONAL = "unidirectional"
ICNT_CHANNEL_MODE_BIDIRECTIONAL_SHARED = "bidirectional_shared"


def _opposite_direction(direction: str) -> str:
    if direction == "N":
        return "S"
    if direction == "S":
        return "N"
    if direction == "E":
        return "W"
    if direction == "W":
        return "E"
    raise ValueError(f"Invalid direction: {direction}")


class IcntConfig:
    def __init__(
        self,
        
        processor_clock_freq: int,
        shape: tuple[int, int], 
        flit_size: int          = parse_mem_cap_str("32B"),
        max_payload_size: int   = 256,
        subnets: int            = 1,
        
        booksim2_enable: bool = True,
        booksim2_module_id: str         = "BOOKSIM",
        booksim2_kwargs: dict[str, Any] = None,
        
        lightweight_router_latency_cycles: int = 1,
        lightweight_link_latency_cycles: int = 1,
        lightweight_flits_per_cycle_per_channel: int = 1,
        lightweight_injection_flits_per_cycle: int = 1,
        lightweight_egress_flits_per_cycle: int = 1,
        lightweight_channel_mode: str = ICNT_CHANNEL_MODE_UNIDIRECTIONAL,
        lightweight_router_allocation_cycles: int = 1,
        lightweight_packet_startup_cycles: int = 1,
        lightweight_min_packet_cycles: int = 1,
        lightweight_payload_issue_gap_cycles: int = 1,
    ):  
        self.shape = shape
        self.flit_size = flit_size
        self.max_payload_size = max_payload_size
        self.subnets = subnets
        
        if lightweight_router_latency_cycles < 0:
            raise ValueError("lightweight_router_latency_cycles must be non-negative")
        if lightweight_link_latency_cycles < 0:
            raise ValueError("lightweight_link_latency_cycles must be non-negative")
        if lightweight_flits_per_cycle_per_channel <= 0:
            raise ValueError("lightweight_flits_per_cycle_per_channel must be positive")
        if lightweight_injection_flits_per_cycle <= 0:
            raise ValueError("lightweight_injection_flits_per_cycle must be positive")
        if lightweight_egress_flits_per_cycle <= 0:
            raise ValueError("lightweight_egress_flits_per_cycle must be positive")
        if lightweight_channel_mode not in [ICNT_CHANNEL_MODE_UNIDIRECTIONAL, ICNT_CHANNEL_MODE_BIDIRECTIONAL_SHARED]:
            raise ValueError(f"Invalid lightweight_channel_mode: {lightweight_channel_mode}")
        if lightweight_router_allocation_cycles <= 0:
            raise ValueError("lightweight_router_allocation_cycles must be positive")
        if lightweight_packet_startup_cycles < 0:
            raise ValueError("lightweight_packet_startup_cycles must be non-negative")
        if lightweight_min_packet_cycles <= 0:
            raise ValueError("lightweight_min_packet_cycles must be positive")
        if lightweight_payload_issue_gap_cycles < 0:
            raise ValueError("lightweight_payload_issue_gap_cycles must be non-negative")
        
        self.lightweight_router_latency_cycles = lightweight_router_latency_cycles
        self.lightweight_link_latency_cycles = lightweight_link_latency_cycles
        self.lightweight_flits_per_cycle_per_channel = lightweight_flits_per_cycle_per_channel
        self.lightweight_injection_flits_per_cycle = lightweight_injection_flits_per_cycle
        self.lightweight_egress_flits_per_cycle = lightweight_egress_flits_per_cycle
        self.lightweight_channel_mode = lightweight_channel_mode
        self.lightweight_router_allocation_cycles = lightweight_router_allocation_cycles
        self.lightweight_packet_startup_cycles = lightweight_packet_startup_cycles
        self.lightweight_min_packet_cycles = lightweight_min_packet_cycles
        self.lightweight_payload_issue_gap_cycles = lightweight_payload_issue_gap_cycles
        
        self.booksim2_enable = booksim2_enable
        self.booksim2_module_id = booksim2_module_id
        self.booksim2_config = None
        if self.booksim2_enable:
            if not PYBOOKSIM2_AVAILABLE:
                raise RuntimeError("BookSim2 is not available. Please ensure that the BookSim2 companion module is properly installed and configured.")
            y_dim = shape[0]
            x_dim = shape[1]
            booksim2_config = BookSim2Config(
                processor_clock_freq=processor_clock_freq,
                flit_size=flit_size,
                subnets=subnets,
                x=x_dim,
                y=y_dim,
                xr=1,   # no concentration by default
                yr=1,   # no concentration by default
            )
            
            if booksim2_kwargs is not None:
                for field, value in booksim2_kwargs.items():
                    booksim2_config.update_field(field, value)
            self.booksim2_config = booksim2_config
        
        # self._core_map: dict[tuple[int, int], int] = {}
        self._core_id_to_coord_map: dict[int, tuple[int, int]] = {}
    
    def update_core_map(self, coord: tuple[int, int], core_id: int):
        # self._core_map[coord] = core_id
        self._core_id_to_coord_map[core_id] = coord
    
    def summary(self) -> dict[str, Any]:
        booksim2_summary = None if self.booksim2_config is None else self.booksim2_config.summary()
        return {
            "shape": self.shape,
            "flit_size": self.flit_size,
            "subnets": self.subnets,
            "booksim2_enable": self.booksim2_enable,
            "booksim2_config": booksim2_summary,
            "lightweight_router_latency_cycles": self.lightweight_router_latency_cycles,
            "lightweight_link_latency_cycles": self.lightweight_link_latency_cycles,
            "lightweight_flits_per_cycle_per_channel": self.lightweight_flits_per_cycle_per_channel,
            "lightweight_injection_flits_per_cycle": self.lightweight_injection_flits_per_cycle,
            "lightweight_egress_flits_per_cycle": self.lightweight_egress_flits_per_cycle,
            "lightweight_channel_mode": self.lightweight_channel_mode,
            "lightweight_router_allocation_cycles": self.lightweight_router_allocation_cycles,
            "lightweight_packet_startup_cycles": self.lightweight_packet_startup_cycles,
            "lightweight_min_packet_cycles": self.lightweight_min_packet_cycles,
            "lightweight_payload_issue_gap_cycles": self.lightweight_payload_issue_gap_cycles,
        }
        

class IcntSimulator:
    def __init__(self, config: IcntConfig):
        self.config = config
        self._link_service_hooks: dict[int, Callable] = {}
        self._next_link_service_hook_id = 0
        self.reset()

    def register_link_service_hook(self, hook: Callable) -> int:
        """Observe (key, start, end, n_flits, flit_size, flits_per_cycle).

        Times describe the reserved physical serialization interval, which
        may lie ahead of the device clock. Hooks survive simulator reset.
        """
        if not callable(hook):
            raise TypeError("A link service hook must be callable.")
        handle = self._next_link_service_hook_id
        self._next_link_service_hook_id += 1
        self._link_service_hooks[handle] = hook
        return handle

    def unregister_link_service_hook(self, handle: int) -> None:
        """Remove one observer without changing the service schedule."""
        del self._link_service_hooks[handle]

    def physical_channel_keys(self) -> tuple[tuple, ...]:
        """Enumerate every physical channel, including unused channels."""
        keys = {}
        rows, columns = self.config.shape
        for subnet in range(self.config.subnets):
            for y in range(rows):
                for x in range(columns):
                    for dy, dx, direction in ((-1, 0, "N"), (1, 0, "S"),
                                               (0, -1, "W"), (0, 1, "E")):
                        target = (y + dy, x + dx)
                        if 0 <= target[0] < rows and 0 <= target[1] < columns:
                            keys[self._physical_channel_key(
                                subnet, (y, x), target, direction)] = None
        return tuple(keys)
        
    def reset(self) -> None:
        self._resource_next_free_cycle: dict[tuple, int] = {}
        # Sum actual scheduler waits at each physical resource. A packet may
        # contribute at several links; this is link-cycle demand, not wall time.
        self._queue_delay_cycles: dict[str, int] = {}
        self._scheduled_flit_bytes = 0
        
    def node_id_to_coord(self, node_id: int) -> tuple[int, int]:
        n_nodes = self.config.shape[0] * self.config.shape[1]
        if node_id < 0 or node_id >= n_nodes:
            raise ValueError(f"Invalid node_id: {node_id}")
        return (node_id // self.config.shape[1], node_id % self.config.shape[1])
    
    def coord_to_node_id(self, coord: tuple[int, int]) -> int:
        row, col = coord
        if row < 0 or row >= self.config.shape[0]:
            raise ValueError(f"Invalid row coordinate: {row}")
        if col < 0 or col >= self.config.shape[1]:
            raise ValueError(f"Invalid column coordinate: {col}")
        return row * self.config.shape[1] + col
    
    def core_id_to_coord(self, core_id: Any) -> tuple[int, int]:
        # for cid, coord in self.config._core_id_to_coord_map.items():
        #     if cid == core_id:
        #         return coord
        if core_id in self.config._core_id_to_coord_map:
            return self.config._core_id_to_coord_map[core_id]
        raise ValueError(f"Core ID {core_id} not found in core map.")
    
    def core_id_to_node_id(self, core_id: Any) -> int:
        return self.coord_to_node_id(self.core_id_to_coord(core_id))
    
    def compute_hop_cnt(self, src_coord: tuple[int, int], dst_coord: tuple[int, int]) -> int:
        return abs(src_coord[0] - dst_coord[0]) + abs(src_coord[1] - dst_coord[1])
    
    def get_xy_route(self, src_coord: tuple[int, int], dst_coord: tuple[int, int]) -> list[dict[str, Any]]:
        route = []
        cur_row, cur_col = src_coord
        dst_row, dst_col = dst_coord
        
        while cur_col != dst_col:
            next_col = cur_col + (1 if dst_col > cur_col else -1)
            direction = "E" if next_col > cur_col else "W"
            next_coord = (cur_row, next_col)
            route.append({"src_coord": (cur_row, cur_col), "dst_coord": next_coord, "direction": direction})
            cur_col = next_col
        
        while cur_row != dst_row:
            next_row = cur_row + (1 if dst_row > cur_row else -1)
            direction = "S" if next_row > cur_row else "N"
            next_coord = (next_row, cur_col)
            route.append({"src_coord": (cur_row, cur_col), "dst_coord": next_coord, "direction": direction})
            cur_row = next_row
        
        return route
    
    def _physical_channel_key(self, subnet: int, src_coord: tuple[int, int], dst_coord: tuple[int, int], direction: str) -> tuple:
        if self.config.lightweight_channel_mode == ICNT_CHANNEL_MODE_BIDIRECTIONAL_SHARED:
            endpoint_a, endpoint_b = (src_coord, dst_coord) if src_coord <= dst_coord else (dst_coord, src_coord)
            return ("physical_channel", subnet, endpoint_a, endpoint_b)
        return ("physical_channel", subnet, src_coord, dst_coord, direction)
    
    def get_resource_sequence(self, src_id: int, dst_id: int, subnet: int) -> list[dict[str, Any]]:
        src_coord = self.node_id_to_coord(src_id)
        dst_coord = self.node_id_to_coord(dst_id)
        route = self.get_xy_route(src_coord, dst_coord)
        resources = [{
            "kind": "injection_port",
            "key": ("injection_port", subnet, src_coord),
            "coord": src_coord,
            "latency_after": 0,
        }]
        
        for hop in route:
            hop_src = hop["src_coord"]
            hop_dst = hop["dst_coord"]
            direction = hop["direction"]
            resources.extend([
                {
                    "kind": "router_output_port",
                    "key": ("router_output_port", subnet, hop_src, direction),
                    "coord": hop_src,
                    "direction": direction,
                    "latency_after": self.config.lightweight_router_latency_cycles,
                },
                {
                    "kind": "physical_channel",
                    "key": self._physical_channel_key(subnet, hop_src, hop_dst, direction),
                    "src_coord": hop_src,
                    "dst_coord": hop_dst,
                    "direction": direction,
                    "latency_after": self.config.lightweight_link_latency_cycles,
                },
                {
                    "kind": "router_input_port",
                    "key": ("router_input_port", subnet, hop_dst, _opposite_direction(direction)),
                    "coord": hop_dst,
                    "direction": _opposite_direction(direction),
                    "latency_after": 0,
                },
            ])
        
        resources.append({
            "kind": "ejection_port",
            "key": ("ejection_port", subnet, dst_coord),
            "coord": dst_coord,
            "latency_after": 0,
        })
        return resources
    
    def _reserve_resource_cycles(self, key: tuple, ready_cycle: int, hold_cycles: int) -> tuple[int, int]:
        start_cycle = max(ready_cycle, self._resource_next_free_cycle.get(key, 0))
        kind = key[0]
        self._queue_delay_cycles[kind] = (
            self._queue_delay_cycles.get(kind, 0) + start_cycle - ready_cycle)
        finish_cycle = start_cycle + hold_cycles
        self._resource_next_free_cycle[key] = finish_cycle
        return start_cycle, finish_cycle

    def _reserve_resource(self, key: tuple, ready_cycle: int, hold_cycles: int) -> dict[str, int]:
        start_cycle, finish_cycle = self._reserve_resource_cycles(key, ready_cycle, hold_cycles)
        return {
            "start_cycle": start_cycle,
            "finish_cycle": finish_cycle,
            "queue_delay_cycles": max(0, start_cycle - ready_cycle),
        }

    def _send_payload(
        self,
        src_id: int,
        dst_id: int,
        src_coord: tuple[int, int],
        dst_coord: tuple[int, int],
        route: list[dict[str, Any]],
        subnet: int,
        n_flits: int,
        is_write: bool,
        is_response: bool,
        current_cycle: int,
        payload_index: int,
        timing: tuple[int, ...],
        profile: bool,
    ) -> int | dict:
        flits_per_channel, injection_rate, egress_rate, router_latency, link_latency, router_alloc_cycles, packet_startup_cycles, min_packet_cycles = timing
        self._scheduled_flit_bytes += n_flits * self.config.flit_size
        serialization_cycles = max(1, math.ceil(n_flits / flits_per_channel))
        injection_cycles = max(1, math.ceil(n_flits / injection_rate))
        egress_cycles = max(1, math.ceil(n_flits / egress_rate))
        scheduled_resources = [] if profile else None

        injection_key = ("injection_port", subnet, src_coord)
        injection_ready = current_cycle + packet_startup_cycles
        injection_start, injection_finish = self._reserve_resource_cycles(injection_key, injection_ready, injection_cycles)
        if profile:
            scheduled_resources.append({
                "kind": "injection_port", "key": injection_key, "coord": src_coord,
                "resource_index": 0, "hold_cycles": injection_cycles,
                "start_cycle": injection_start, "finish_cycle": injection_finish,
                "queue_delay_cycles": max(0, injection_start - injection_ready),
            })
        head_ready_cycle = injection_start
        tail_ready_cycle = injection_finish

        for hop_index, hop in enumerate(route):
            hop_src = hop["src_coord"]
            hop_dst = hop["dst_coord"]
            direction = hop["direction"]
            router_key = ("router_output_port", subnet, hop_src, direction)
            router_ready = head_ready_cycle
            router_start, router_finish = self._reserve_resource_cycles(router_key, router_ready, router_alloc_cycles)
            if profile:
                scheduled_resources.append({
                    "kind": "router_output_port", "key": router_key, "coord": hop_src, "direction": direction,
                    "resource_index": 1 + 2 * hop_index, "hold_cycles": router_alloc_cycles,
                    "start_cycle": router_start, "finish_cycle": router_finish,
                    "queue_delay_cycles": max(0, router_start - router_ready),
                })

            channel_key = self._physical_channel_key(subnet, hop_src, hop_dst, direction)
            channel_ready = router_finish + router_latency
            channel_start, channel_finish = self._reserve_resource_cycles(channel_key, channel_ready, serialization_cycles)
            if self._link_service_hooks:
                for hook in tuple(self._link_service_hooks.values()):
                    hook(channel_key, channel_start, channel_finish, n_flits,
                         self.config.flit_size, flits_per_channel)
            if profile:
                scheduled_resources.append({
                    "kind": "physical_channel", "key": channel_key, "src_coord": hop_src,
                    "dst_coord": hop_dst, "direction": direction,
                    "resource_index": 2 + 2 * hop_index, "hold_cycles": serialization_cycles,
                    "start_cycle": channel_start, "finish_cycle": channel_finish,
                    "queue_delay_cycles": max(0, channel_start - channel_ready),
                })

            head_ready_cycle = channel_start + link_latency
            tail_ready_cycle = channel_finish + link_latency

        ejection_key = ("ejection_port", subnet, dst_coord)
        ejection_start, ejection_finish = self._reserve_resource_cycles(ejection_key, tail_ready_cycle, egress_cycles)
        if profile:
            scheduled_resources.append({
                "kind": "ejection_port", "key": ejection_key, "coord": dst_coord,
                "resource_index": 1 + 2 * len(route), "hold_cycles": egress_cycles,
                "start_cycle": ejection_start, "finish_cycle": ejection_finish,
                "queue_delay_cycles": max(0, ejection_start - tail_ready_cycle),
            })

        finish_cycle = max(ejection_finish, current_cycle + min_packet_cycles)
        if not profile:
            return finish_cycle
        return {
            "payload_index": payload_index,
            "current_cycle": current_cycle,
            "finish_cycle": finish_cycle,
            "latency_cycles": finish_cycle - current_cycle,
            "src_id": src_id,
            "dst_id": dst_id,
            "src_coord": src_coord,
            "dst_coord": dst_coord,
            "subnet": subnet,
            "n_flits": n_flits,
            "is_write": is_write,
            "is_response": is_response,
            "hop_count": self.compute_hop_cnt(src_coord, dst_coord),
            "serialization_cycles": serialization_cycles,
            "injection_cycles": injection_cycles,
            "egress_cycles": egress_cycles,
            "resources": scheduled_resources,
        }

    def send_request(
        self,
        src_core_id: Any,
        dst_core_id: Any,
        data_size: int,
        is_write: bool = False,
        is_response: bool | None = None,
        current_cycle: int = 0,
        *,
        profile: bool = False,
    ) -> dict:
        """Return completion cycles; include payload and resource traces with profile=True."""
        if current_cycle < 0:
            raise ValueError("current_cycle must be non-negative")
        if data_size < 0:
            raise ValueError(f"Invalid data_size: {data_size}")
        if is_response is None:
            is_response = not is_write

        src_id = self.core_id_to_node_id(src_core_id)
        dst_id = self.core_id_to_node_id(dst_core_id)
        n_flits = math.ceil(data_size / self.config.flit_size)
        if n_flits == 0:
            if not profile:
                return {"finish_cycle": current_cycle, "latency_cycles": 0}
            return {
                "current_cycle": current_cycle,
                "finish_cycle": current_cycle,
                "latency_cycles": 0,
                "src_core_id": src_core_id,
                "dst_core_id": dst_core_id,
                "src_id": src_id,
                "dst_id": dst_id,
                "data_size": data_size,
                "n_flits": 0,
                "n_payloads": 0,
                "is_write": is_write,
                "is_response": is_response,
                "payloads": [],
            }

        n_payloads = math.ceil(n_flits / self.config.max_payload_size)
        payload_issue_gap = max(0, getattr(self.config, "lightweight_payload_issue_gap_cycles", 1))
        src_coord = self.node_id_to_coord(src_id)
        dst_coord = self.node_id_to_coord(dst_id)
        route = self.get_xy_route(src_coord, dst_coord)
        timing = (
            self.config.lightweight_flits_per_cycle_per_channel,
            self.config.lightweight_injection_flits_per_cycle,
            self.config.lightweight_egress_flits_per_cycle,
            self.config.lightweight_router_latency_cycles,
            self.config.lightweight_link_latency_cycles,
            max(1, getattr(self.config, "lightweight_router_allocation_cycles", 1)),
            max(0, getattr(self.config, "lightweight_packet_startup_cycles", 1)),
            max(1, getattr(self.config, "lightweight_min_packet_cycles", 1)),
        )
        payloads = [] if profile else None
        finish_cycle = current_cycle
        for payload_index in range(n_payloads):
            payload_flits = min(self.config.max_payload_size, n_flits - payload_index * self.config.max_payload_size)
            subnet = (src_id + dst_id + payload_index) % self.config.subnets
            payload = self._send_payload(
                src_id, dst_id, src_coord, dst_coord, route, subnet, payload_flits, is_write, is_response,
                current_cycle + payload_index * payload_issue_gap, payload_index, timing, profile,
            )
            if profile:
                payloads.append(payload)
                finish_cycle = max(finish_cycle, payload["finish_cycle"])
            else:
                finish_cycle = max(finish_cycle, payload)

        if not profile:
            return {"finish_cycle": finish_cycle, "latency_cycles": finish_cycle - current_cycle}
        return {
            "current_cycle": current_cycle,
            "finish_cycle": finish_cycle,
            "latency_cycles": finish_cycle - current_cycle,
            "src_core_id": src_core_id,
            "dst_core_id": dst_core_id,
            "src_id": src_id,
            "dst_id": dst_id,
            "src_coord": src_coord,
            "dst_coord": dst_coord,
            "data_size": data_size,
            "n_flits": n_flits,
            "n_payloads": n_payloads,
            "is_write": is_write,
            "is_response": is_response,
            "payloads": payloads,
        }

    @property
    def queue_delay_cycles(self) -> dict[str, int]:
        """Accumulated actual queue-delay cycles by NoC resource kind."""
        return dict(self._queue_delay_cycles)

    @property
    def scheduled_flit_bytes(self) -> int:
        """Payload bytes after NoC flit rounding, counted once per payload."""
        return self._scheduled_flit_bytes

    @property
    def resource_next_free_cycle(self) -> dict[tuple, int]:
        return dict(self._resource_next_free_cycle)


class IcntContext:
    def __init__(self, config: IcntConfig,):
        self._config = config
        if self._config.booksim2_enable:
            self._simulator = None
        else:
            self._simulator = IcntSimulator(config)
    
    def core_id_to_coord(self, core_id: Any) -> tuple[int, int]:
        if core_id not in self.core_id_to_coord_map:
            raise ValueError(f"Core ID {core_id} not found in core map.")
        return self.core_id_to_coord_map[core_id]
    
    def compute_hop_cnt(self, src_coord: tuple[int, int], dst_coord: tuple[int, int]) -> int:
        return abs(src_coord[0] - dst_coord[0]) + abs(src_coord[1] - dst_coord[1])

    def get_data_packet_latency(self, src_id: int, dst_id: int, data_size: int) -> int:
        src_coord = self.core_id_to_coord(src_id)
        dst_coord = self.core_id_to_coord(dst_id)
        hop_cnt = self.compute_hop_cnt(src_coord, dst_coord)
        return hop_cnt + (data_size // self.config.flit_size) + 1
    
    def get_icnt_data_transfer_args(self, src_core_id: int, dst_core_id: int, data_size: int, is_write: bool) -> list[dict[str, int]]:
        src_coord = self.core_id_to_coord(src_core_id)
        dst_coord = self.core_id_to_coord(dst_core_id)
        
        src_id = src_coord[0] * self.config.shape[1] + src_coord[1]
        dst_id = dst_coord[0] * self.config.shape[1] + dst_coord[1]
        
        n_flits = math.ceil(data_size / self.config.flit_size)
        n_payloads = math.ceil(n_flits / self.config.max_payload_size)
        payload_size = min(n_flits, self.config.max_payload_size)
        
        return [{
            "src_id": src_id,
            "dst_id": dst_id,
            "subnet": (src_id + dst_id + i) % self.config.subnets,
            "n_flits": min(payload_size, n_flits - i * payload_size),
            "is_write": is_write,
            "is_response": not is_write,
        } for i in range(n_payloads)]
        
    @property
    def flit_size(self) -> int:
        return self.config.flit_size
    
    @property
    def max_payload_size(self) -> int:
        return self.config.max_payload_size
    
    @property
    def booksim2_enable(self) -> bool:
        return self.config.booksim2_enable

    @property
    def config(self) -> IcntConfig:
        return self._config
    
    @property
    def core_id_to_coord_map(self) -> dict[int, tuple[int, int]]:
        return self._config._core_id_to_coord_map
    
    @property
    def is_icnt_simulator_enabled(self) -> bool:
        return self._simulator is not None
    
    @property
    def simulator(self) -> IcntSimulator:
        if self._simulator is None:
            raise RuntimeError("Interconnect simulator is not available. Please use the BookSim2 companion module instead.")
        return self._simulator
