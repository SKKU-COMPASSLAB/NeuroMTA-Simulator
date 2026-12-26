"""Segmented Emformer encoder graphs with bounded, per-stream persistent state."""

import torch

from neuromta.system.software.api import *
from neuromta.system.software.nn.common import MeshNetworkBase

__all__ = ["Emformer", "EmformerState"]


class EmformerState:
    """Own fixed-capacity layer caches; lengths are known while tracing the graph."""

    def __init__(self, model, batch_size, stream_id):
        self.model = model
        self.batch_size = batch_size
        self.stream_id = stream_id
        self.position = 0
        self.num_segments = 0
        self.layers = []
        for index in range(model.num_layers):
            prefix = f"{stream_id}/layer{index}"
            layer = {}
            for name, length in (("memory", model.max_memory_size), ("left_key", model.left_context_length), ("left_value", model.left_context_length)):
                layer[name] = None if length == 0 else MeshTensorDescriptor((batch_size, length, model.input_dim), model.tile_shape, model.dtype).as_persistent(f"{prefix}/{name}").to_device_memory()
            layer["past_length"] = MeshTensorDescriptor((1,), (1,), torch.int32).as_persistent(f"{prefix}/past_length").to_device_memory()
            self.layers.append(layer)
        self.layers = tuple(self.layers)

    @property
    def left_valid(self):
        return min(self.model.left_context_length, self.position)

    @property
    def memory_valid(self):
        return min(self.model.max_memory_size, self.num_segments)

    @property
    def storage_descriptors(self):
        return tuple(tensor for layer in self.layers for tensor in layer.values() if tensor is not None)

    def reset(self):
        """Start a new utterance; stale cache entries are excluded until overwritten."""
        self.position = 0
        self.num_segments = 0


class Emformer(MeshNetworkBase):
    """EM-24L encoder; inputs are already projected B,T,D acoustic features."""

    def __init__(self, input_dim=512, num_layers=24, num_heads=8, ffn_dim=2048, segment_length=32, left_context_length=16, right_context_length=8, max_memory_size=4, activation="relu", tanh_on_mem=False, dropout=0.0):
        super().__init__()
        dimensions = (input_dim, num_layers, num_heads, ffn_dim, segment_length)
        contexts = (left_context_length, right_context_length, max_memory_size)
        if any(isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in dimensions) or any(isinstance(n, bool) or not isinstance(n, int) or n < 0 for n in contexts):
            raise ValueError("Model dimensions must be positive integers and context lengths must be nonnegative integers.")
        if input_dim % num_heads:
            raise ValueError("input_dim must be divisible by num_heads.")
        if activation not in ("relu", "gelu", "silu"):
            raise ValueError("activation must be relu, gelu, or silu.")
        if tanh_on_mem or dropout != 0:
            raise ValueError("This inference graph supports tanh_on_mem=False and dropout=0 only.")
        context = get_global_mesh_device_context()
        if context is None:
            raise RuntimeError("The model must be constructed within a MeshDeviceRuntimeContext.")
        self.context = context
        self.input_dim, self.num_layers, self.num_heads = input_dim, num_layers, num_heads
        self.ffn_dim, self.segment_length = ffn_dim, segment_length
        self.left_context_length, self.right_context_length, self.max_memory_size = contexts
        self.activation = activation
        self.tile_shape = context.default_tile_shape
        self.dtype = context.default_dtype
        self.parameter_namespace = f"{type(self).__module__}.{type(self).__qualname__}:{id(self):x}"
        self.parameters = {}
        self._stream_count = 0
        self._test_params = {"stage_shapes": {}, "segments": [], "context_profile": {
            "center": segment_length, "right": right_context_length, "left": left_context_length,
            "max_memory": max_memory_size, "setting_origin": "experiment_baseline_not_XRBench_context"}}
        self.layers = []
        for index in range(num_layers):
            name = f"layer{index}"
            self.layers.append({"input_norm": self._norm_parameters(f"{name}/input_norm", input_dim),
                                "query": self._linear_parameters(f"{name}/query", input_dim, input_dim),
                                "key_value": self._linear_parameters(f"{name}/key_value", input_dim, 2 * input_dim),
                                "out": self._linear_parameters(f"{name}/out", input_dim, input_dim),
                                "ffn_norm": self._norm_parameters(f"{name}/ffn_norm", input_dim),
                                "ffn_in": self._linear_parameters(f"{name}/ffn_in", input_dim, ffn_dim),
                                "ffn_out": self._linear_parameters(f"{name}/ffn_out", ffn_dim, input_dim),
                                "output_norm": self._norm_parameters(f"{name}/output_norm", input_dim)})
        self.layers = tuple(self.layers)

    def init_state(self, batch_size=1):
        """Create an independent stream without reading or initializing invalid slots."""
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")
        self._stream_count += 1
        return EmformerState(self, batch_size, f"{self.parameter_namespace}/stream{self._stream_count}")

    def _check_features(self, features):
        if get_global_mesh_device_context() is not self.context:
            raise ValueError("Emformer must be traced in the context that owns its parameters and state.")
        if not isinstance(features, MeshTensorDescriptor):
            raise TypeError("Emformer features must be a MeshTensorDescriptor.")
        if len(features.shape) != 3 or features.shape[-1] != self.input_dim or features.dtype != self.dtype:
            raise ValueError("Emformer expects B,T,input_dim features with the model dtype.")

    def _time_slice(self, tensor, start, length):
        return self._reindex(tensor, (tensor.shape[0], length, tensor.shape[2]), "slice", offsets=(0, start, 0))

    def _mean_time(self, tensor):
        # The reduction API operates on the last dimension, so materialize B,D,T.
        transposed = self._permute_copy(tensor, (0, 2, 1))
        return self._permute_copy(mesh_mean(transposed, dim=-1), (0, 2, 1))

    def _heads(self, tensor):
        batch, tokens, _ = tensor.shape
        divided = self._reindex(tensor, (batch, tokens, self.num_heads, self.input_dim // self.num_heads), tile_shape=(1, tensor.tile_shape[-2], 1, tensor.tile_shape[-1]))
        return self._permute_copy(divided, (0, 2, 1, 3), tile_shape=self.tile_shape)

    def _merge_heads(self, tensor):
        ordered = self._permute_copy(tensor, (0, 2, 1, 3), tile_shape=(1, tensor.tile_shape[-2], 1, tensor.tile_shape[-1]))
        return self._reindex(ordered, (tensor.shape[0], tensor.shape[2], self.input_dim), tile_shape=self.tile_shape)

    def _mask(self, memory, left, center_valid, right_valid):
        # Key order is memory/right/left/center; the last query is the summary.
        center, right = self.segment_length, self.right_context_length
        summary = int(self.max_memory_size > 0)
        queries, keys = right + center + summary, memory + right + left + center
        name = f"mask/{memory}/{left}/{center_valid}/{right_valid}"
        if name not in self.parameters:
            mask = self._parameter(name, 1, 1, queries, keys)
            mask._test_params = {"constant_pattern": "emformer_segment_mask", "memory_tokens": memory,
                                 "right_tokens": right, "left_tokens": left, "center_tokens": center,
                                 "center_valid": center_valid, "right_valid": right_valid,
                                 "summary_queries": summary, "valid_value": 0.0, "padding_value": -1e8}
        return self.parameters[name]

    def _cache_tail(self, previous, current, valid, capacity):
        # Only valid center entries enter the cache; right-context keys never do.
        parts = [] if valid == 0 else [self._time_slice(previous, capacity - valid, valid)]
        parts.append(current)
        joined = parts[0] if len(parts) == 1 else self._cat(parts, dim=1)
        length = min(capacity, joined.shape[1])
        tail = self._time_slice(joined, joined.shape[1] - length, length)
        return mesh_pad(tail, ((0, 0), (capacity - length, 0), (0, 0))) if length < capacity else tail

    def infer(self, chunk, state=None, *, center_valid=None, right_valid=None):
        """Trace one fixed S+R segment and commit bounded caches after its center."""
        self._check_features(chunk)
        center, right = self.segment_length, self.right_context_length
        if chunk.shape[1] != center + right:
            raise ValueError("infer requires exactly segment_length + right_context_length tokens.")
        center_valid = center if center_valid is None else center_valid
        right_valid = right if right_valid is None else right_valid
        if isinstance(center_valid, bool) or not isinstance(center_valid, int) or not 1 <= center_valid <= center:
            raise ValueError("center_valid must be between 1 and segment_length.")
        if isinstance(right_valid, bool) or not isinstance(right_valid, int) or not 0 <= right_valid <= right:
            raise ValueError("right_valid must be between 0 and right_context_length.")
        if center_valid < center and right_valid:
            raise ValueError("A partial final center cannot have valid right context.")
        if state is None:
            state = self.init_state(chunk.shape[0])
        if not isinstance(state, EmformerState) or state.model is not self or state.batch_size != chunk.shape[0]:
            raise ValueError("state must belong to this Emformer and match the input batch size.")
        left, memory = state.left_valid, state.memory_valid
        utterance = self._time_slice(chunk, 0, center)
        right_context = None if right == 0 else self._time_slice(chunk, center, right)
        incoming = self._mean_time(self._time_slice(utterance, 0, center_valid)) if self.max_memory_size else None
        mask = self._mask(memory, left, center_valid, right_valid)
        self._test_params["segments"].append({"position": state.position, "center_valid": center_valid,
            "right_valid": right_valid, "past_left_valid": left, "past_memory_valid": memory,
            "mask": mask, "state_id": state.stream_id})
        for index, layer in enumerate(self.layers):
            cache = state.layers[index]
            residual = utterance if right_context is None else self._cat((right_context, utterance), dim=1)
            normalized = mesh_layer_norm(residual, *layer["input_norm"])
            normalized_center = self._time_slice(normalized, right, center)
            query_input = normalized
            if self.max_memory_size:
                summary = self._record("summary", self._mean_time(self._time_slice(normalized_center, 0, center_valid)))
                query_input = self._cat((normalized, summary), dim=1)
            query = self._linear(query_input, layer["query"])
            # Cached memory is projected once per segment; cached left K/V is reused.
            key_input = normalized if memory == 0 else self._cat((self._time_slice(cache["memory"], self.max_memory_size - memory, memory), normalized), dim=1)
            projected = self._linear(key_input, layer["key_value"])
            key = self._slice_channels(projected, 0, self.input_dim)
            value = self._slice_channels(projected, self.input_dim, self.input_dim)
            current_key = self._time_slice(key, memory + right, center_valid)
            current_value = self._time_slice(value, memory + right, center_valid)
            if left:
                prefix = memory + right
                key_parts, value_parts = [], []
                if prefix:
                    key_parts.append(self._time_slice(key, 0, prefix))
                    value_parts.append(self._time_slice(value, 0, prefix))
                key_parts.extend((self._time_slice(cache["left_key"], self.left_context_length - left, left), self._time_slice(key, prefix, center)))
                value_parts.extend((self._time_slice(cache["left_value"], self.left_context_length - left, left), self._time_slice(value, prefix, center)))
                key, value = self._cat(key_parts, dim=1), self._cat(value_parts, dim=1)
            attention = mesh_sdpa(self._heads(query), self._heads(key), self._heads(value), mask=mask, scale=(self.input_dim // self.num_heads) ** -0.5)
            projected_output = self._linear(self._merge_heads(attention), layer["out"])
            next_memory = mesh_clamp(self._time_slice(projected_output, right + center, 1), -10, 10) if self.max_memory_size else None
            output = mesh_add(self._time_slice(projected_output, 0, right + center), residual)
            hidden = self._record("ffn_hidden", self._linear(mesh_layer_norm(output, *layer["ffn_norm"]), layer["ffn_in"]))
            hidden = {"relu": mesh_relu, "gelu": mesh_gelu, "silu": mesh_silu}[self.activation](hidden)
            output = mesh_layer_norm(mesh_add(output, self._linear(hidden, layer["ffn_out"])), *layer["output_norm"])
            utterance = self._time_slice(output, right, center)
            right_context = None if right == 0 else self._time_slice(output, 0, right)
            if self.left_context_length:
                mesh_store(self._cache_tail(cache["left_key"], current_key, left, self.left_context_length), cache["left_key"])
                mesh_store(self._cache_tail(cache["left_value"], current_value, left, self.left_context_length), cache["left_value"])
            if self.max_memory_size:
                # Store this layer's incoming memory, not its own summary output.
                mesh_store(self._cache_tail(cache["memory"], incoming, memory, self.max_memory_size), cache["memory"])
            counter_input = cache["past_length"]
            if state.position == 0:
                if "counter_zero" not in self.parameters:
                    zero = MeshTensorDescriptor((1,), (1,), torch.int32, tensor_type=MeshTensorType.WEIGHT)
                    zero.parameter_id = f"{self.parameter_namespace}/counter_zero"
                    zero._test_params = {"constant_value": 0}
                    self.parameters["counter_zero"] = zero
                counter_input = self.parameters["counter_zero"]
            mesh_store(mesh_add(counter_input, center_valid), cache["past_length"])
            incoming = next_memory
        self._record("center_segment", utterance)
        if right_context is not None:
            self._record("right_context", right_context)
        state.position += center_valid
        state.num_segments += 1
        return self._time_slice(utterance, 0, center_valid), state

    def forward(self, features, state=None):
        """Trace consecutive centers, using only available lookahead from this call."""
        self._check_features(features)
        outputs = []
        for start in range(0, features.shape[1], self.segment_length):
            center_valid = min(self.segment_length, features.shape[1] - start)
            center = self._time_slice(features, start, center_valid)
            if center_valid < self.segment_length:
                center = mesh_pad(center, ((0, 0), (0, self.segment_length - center_valid), (0, 0)))
            chunk = center
            right_valid = min(self.right_context_length, features.shape[1] - start - center_valid)
            if self.right_context_length:
                if right_valid:
                    lookahead = self._time_slice(features, start + center_valid, right_valid)
                    if right_valid < self.right_context_length:
                        lookahead = mesh_pad(lookahead, ((0, 0), (0, self.right_context_length - right_valid), (0, 0)))
                    chunk = self._cat((center, lookahead), dim=1)
                else:
                    chunk = mesh_pad(center, ((0, 0), (0, self.right_context_length), (0, 0)))
            output, state = self.infer(chunk, state, center_valid=center_valid, right_valid=right_valid)
            outputs.append(output)
        return outputs[0] if len(outputs) == 1 else self._cat(outputs, dim=1), state
