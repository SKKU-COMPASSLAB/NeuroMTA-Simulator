"""HRViT-b1 with cross-shaped attention and a SegFormer-style dense head."""

import math

from neuromta.system.software.api import *
from neuromta.system.software.nn.common import MeshNetworkBase

__all__ = ["HRViTB1"]


class HRViTB1(MeshNetworkBase):
    CHANNELS = ((32,), (32, 64), (32, 64, 128), (32, 64, 128), (32, 64, 128, 256), (32, 64, 128, 256))
    REPEATS = ((1,), (1, 1), (1, 1, 6), (1, 1, 6), (1, 1, 6, 2), (1, 1, 2, 2))
    WINDOW_SIZES = (1, 2, 7, 7)

    def __init__(self, image_size=224, num_classes=150, head="segformer", head_width=256):
        super().__init__()
        if head != "segformer":
            raise ValueError("HRViTB1 supports only the specified SegFormer-style head.")
        if any(isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in (num_classes, head_width)):
            raise ValueError("num_classes and head_width must be positive integers.")
        self._init_graph(image_size)
        self.num_classes, self.head_width = num_classes, head_width
        self.stem = (self._conv_parameters("stem/0", 3, 32), self._conv_parameters("stem/1", 32, 64))
        self.stages = []
        previous = (64,)
        for stage, (channels, repeats) in enumerate(zip(self.CHANNELS, self.REPEATS)):
            name = f"stage{stage + 1}"
            fusion_channels = previous if len(previous) == len(channels) else previous + (channels[-1],)
            fusion = []
            for level, output in enumerate(fusion_channels):
                paths = []
                for source, inputs in enumerate(previous):
                    path = f"{name}/fusion/{level}/{source}"
                    stride = 2 ** max(0, level - source)
                    paths.append(None if level == source else {
                        "depthwise": self._conv_parameters(f"{path}/depthwise", inputs, inputs, stride + 1, groups=inputs) if source < level else None,
                        "project": self._conv_parameters(f"{path}/project", inputs, output, 1), "stride": stride})
                fusion.append(tuple(paths))
            branches = []
            for level, (inputs, output, count) in enumerate(zip(fusion_channels, channels, repeats)):
                branch_name = f"{name}/branch{level}"
                branches.append({"pointwise": self._conv_parameters(f"{branch_name}/patch/pointwise", inputs, output, 1),
                                 "depthwise": self._conv_parameters(f"{branch_name}/patch/depthwise", output, output, groups=output),
                                 "patch_norm": self._norm_parameters(f"{branch_name}/patch/norm", output),
                                 "blocks": tuple(self._block_parameters(f"{branch_name}/block{i}", output) for i in range(count)),
                                 "norm": self._norm_parameters(f"{branch_name}/norm", output)})
            self.stages.append({"fusion": tuple(fusion), "branches": tuple(branches)})
            previous = channels
        self.stages = tuple(self.stages)
        self.decoder_projections = tuple(self._linear_parameters(f"decoder/project{i}", c, head_width) for i, c in enumerate(self.CHANNELS[-1]))
        self.decoder_fusion = self._conv_parameters("decoder/fusion", 4 * head_width, head_width, 1)
        self.decoder_logits = self._conv_parameters("decoder/logits", head_width, num_classes, 1)

    def _block_parameters(self, name, channels):
        # The author implementation selects the larger power-of-two DES factor as p.
        p = 2 ** ((int(math.log2(channels)) + 1) // 2)
        k = channels // p
        return {"attn_norm": self._norm_parameters(f"{name}/attention/norm", channels),
                "qv": self._linear_parameters(f"{name}/attention/qv", channels, 2 * channels),
                "parallel": self._conv_parameters(f"{name}/attention/parallel", channels, channels, groups=channels),
                "project": self._linear_parameters(f"{name}/attention/project", channels, channels),
                "bn": self._norm_parameters(f"{name}/attention/bn", channels),
                "des_right": self._linear_parameters(f"{name}/des/right", p, p),
                "des_left": self._linear_parameters(f"{name}/des/left", k, k), "p": p, "k": k,
                "ffn_norm": self._norm_parameters(f"{name}/ffn/norm", channels),
                "expand": self._linear_parameters(f"{name}/ffn/expand", channels, 4 * channels),
                "mix3": self._conv_parameters(f"{name}/ffn/mix3", 2 * channels, 2 * channels, 3, groups=2 * channels),
                "mix5": self._conv_parameters(f"{name}/ffn/mix5", 2 * channels, 2 * channels, 5, groups=2 * channels),
                "reduce": self._linear_parameters(f"{name}/ffn/reduce", 4 * channels, channels)}

    def _stripe_attention(self, query, value, window, horizontal, name):
        """Pack stripes into batch/head/sequence/dim without inter-stripe attention."""
        batch, height, width, channels = query.shape
        dimension = min(32, channels)
        heads = channels // dimension
        axis = 1 if horizontal else 2
        length = height if horizontal else width
        padding = (-length) % window
        if padding:
            pads = [(0, 0)] * 4
            pads[axis] = (0, padding)
            query, value = mesh_pad(query, pads), mesh_pad(value, pads)
        stripes = query.shape[axis] // window
        tokens = window * (width if horizontal else height)
        shape = (batch * stripes, heads, tokens, dimension)
        geometry = dict(window=window, horizontal=horizontal, head_dim=dimension)
        q = self._reindex(query, shape, "stripe_pack", **geometry)
        v = self._reindex(value, shape, "stripe_pack", **geometry)
        mask = None
        if padding:
            key = f"{name}/mask/{batch}/{height}/{width}"
            mask = self.parameters.get(key)
            if mask is None:
                mask = self._parameter(key, batch * stripes, 1, tokens, tokens)
                mask._test_params = {"constant_pattern": "stripe_tail_mask", "stripes_per_batch": stripes,
                                     "last_valid_tokens": (window - padding) * (width if horizontal else height),
                                     "valid_value": 0.0, "padding_value": -100.0}
        # K and V are the same tensor, with no additional key projection/copy.
        result = mesh_sdpa(q, v, v, mask=mask, scale=dimension ** -0.5)
        padded_shape = (batch, query.shape[1], query.shape[2], channels)
        result = self._reindex(result, padded_shape, "stripe_unpack", **geometry)
        if padding:
            result = self._reindex(result, (batch, height, width, channels), "slice", offsets=(0, 0, 0, 0))
        return result

    def _des(self, x, block):
        p, k = block["p"], block["k"]
        # Keep the spatial width tiled while the factored channel axis changes.
        tile = x.tile_shape[:-1] + (1, x.tile_shape[-1])
        y = self._reindex(x, x.shape[:-1] + (k, p), tile_shape=tile)
        y = self._linear(y, block["des_right"])
        dims = tuple(range(len(y.shape) - 2)) + (len(y.shape) - 1, len(y.shape) - 2)
        y = mesh_gelu(self._permute_copy(y, dims, tile_shape=tile))
        y = self._linear(y, block["des_left"])
        y = self._permute_copy(y, dims, tile_shape=tile)
        return self._reindex(y, x.shape, tile_shape=x.tile_shape)

    def _block(self, x, block, window, name):
        normalized = mesh_layer_norm(x, *block["attn_norm"])
        channels = x.shape[-1]
        qv = self._linear(normalized, block["qv"])
        query = self._slice_channels(qv, 0, channels)
        value = self._slice_channels(qv, channels, channels)
        parallel = self._conv(mesh_hard_swish(value), block["parallel"])
        horizontal = self._stripe_attention(self._slice_channels(query, 0, channels // 2), self._slice_channels(value, 0, channels // 2), window, True, f"{name}/horizontal")
        vertical = self._stripe_attention(self._slice_channels(query, channels // 2, channels // 2), self._slice_channels(value, channels // 2, channels // 2), window, False, f"{name}/vertical")
        attended = mesh_hard_swish(mesh_add(self._cat((horizontal, vertical)), parallel))
        attended = mesh_batch_norm_inference(self._linear(attended, block["project"]), *block["bn"])
        x = mesh_add(mesh_add(attended, self._des(x, block)), x)
        normalized = mesh_layer_norm(x, *block["ffn_norm"])
        expanded = self._linear(normalized, block["expand"])
        first = self._conv(self._slice_channels(expanded, 0, 2 * channels), block["mix3"])
        second = self._conv(self._slice_channels(expanded, 2 * channels, 2 * channels), block["mix5"])
        mixed = mesh_gelu(self._cat((first, second)))
        return mesh_add(self._linear(mixed, block["reduce"]), x)

    def forward_features(self, image):
        """Return the four dense b1 feature branches before the decoder."""
        self._check_image(image)
        x = self._record("stem_1", mesh_relu(self._conv(image, self.stem[0], stride=2)))
        x = self._record("stem_2", mesh_relu(self._conv(x, self.stem[1], stride=2)))
        features = (x,)
        for stage_index, stage in enumerate(self.stages):
            fused = []
            for level, paths in enumerate(stage["fusion"]):
                target = (image.shape[1] // (4 * 2 ** level), image.shape[2] // (4 * 2 ** level))
                total = None
                for source, path in enumerate(paths):
                    value = features[source]
                    if path is not None:
                        if path["depthwise"] is not None:
                            value = self._conv(value, path["depthwise"], stride=path["stride"])
                        value = self._conv(value, path["project"])
                        if source > level:
                            value = mesh_interpolate(value, target, mode="nearest")
                    total = value if total is None else mesh_add(total, value)
                fused.append(mesh_gelu(total))
            features = []
            for level, (value, branch) in enumerate(zip(fused, stage["branches"])):
                value = self._conv(self._conv(value, branch["pointwise"]), branch["depthwise"])
                value = mesh_layer_norm(value, *branch["patch_norm"])
                for block_index, block in enumerate(branch["blocks"]):
                    value = self._block(value, block, self.WINDOW_SIZES[level], f"stage{stage_index + 1}/branch{level}/block{block_index}")
                value = mesh_layer_norm(value, *branch["norm"])
                features.append(self._record(f"stage{stage_index + 1}/branch{level + 1}", value))
            features = tuple(features)
        return tuple(self._record(f"branch_{level + 1}", value) for level, value in enumerate(features))

    def forward(self, image):
        """Return dense segmentation logits, without host argmax."""
        features = self.forward_features(image)
        projected = []
        for value, parameters in zip(features, self.decoder_projections):
            value = self._linear(value, parameters)
            if value.shape[1:3] != features[0].shape[1:3]:
                value = mesh_interpolate(value, features[0].shape[1:3], mode="bilinear", align_corners=False)
            projected.append(value)
        fused = mesh_relu(self._conv(self._cat(tuple(projected)), self.decoder_fusion))
        logits = self._conv(fused, self.decoder_logits)
        return self._record("logits", mesh_interpolate(logits, self.image_size, mode="bilinear", align_corners=False))
