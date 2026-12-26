from itertools import count

from neuromta.system.software.api import *
from neuromta.system.software.nn.common import MeshNetworkBase


__all__ = ["RITNet"]


# An object address may be reused after garbage collection; weights must stay per instance.
_INSTANCE_IDS = count()


class RITNet(MeshNetworkBase):
    """RITnet eye segmentation with batch normalization folded into convolutions."""

    _NUM_DOWN_BLOCKS = 5

    def __init__(self, image_size: int | tuple[int, int]=(100, 160), num_classes: int=4, num_channels: int=1, channel_size: int=32, leaky_slope: float=0.01):
        super().__init__()
        self.image_size = (image_size, image_size) if isinstance(image_size, int) and not isinstance(image_size, bool) else tuple(image_size)
        values = {"num_classes": num_classes, "num_channels": num_channels, "channel_size": channel_size}
        minimum_size = 2 ** (self._NUM_DOWN_BLOCKS - 1)
        if len(self.image_size) != 2 or any(not isinstance(value, int) or isinstance(value, bool) or value < minimum_size for value in self.image_size):
            raise ValueError(f"image_size must contain two integers of at least {minimum_size}.")
        if any(not isinstance(value, int) or isinstance(value, bool) or value <= 0 for value in values.values()):
            raise ValueError(f"RITNet dimensions must be positive integers: {values}")
        if not isinstance(leaky_slope, (int, float)) or isinstance(leaky_slope, bool) or not 0 <= leaky_slope < 1:
            raise ValueError("leaky_slope must be in [0, 1).")
        context = get_global_mesh_device_context()
        if context is None:
            raise RuntimeError("RITNet must be constructed within a MeshDeviceRuntimeContext.")
        self.tile_shape = context.default_tile_shape
        if channel_size % self.tile_shape[-1]:
            raise ValueError(f"channel_size={channel_size} must be divisible by tile width {self.tile_shape[-1]} for tile-aligned concatenation.")
        self.num_classes = num_classes
        self.num_channels = num_channels
        self.leaky_slope = float(leaky_slope)
        parameter_namespace = f"{type(self).__module__}.{type(self).__qualname__}:{next(_INSTANCE_IDS)}"

        def parameter(name: str, *shape: int) -> MeshTensorDescriptor:
            tensor = MeshTensorDescriptor(shape=shape, tile_shape=self.tile_shape[-min(len(self.tile_shape), len(shape)):], dtype=context.default_dtype, tensor_type=MeshTensorType.WEIGHT)
            tensor.parameter_id = f"{parameter_namespace}/{name}"
            return tensor

        def conv(name: str, input_channels: int, output_channels: int, kernel_size: int) -> dict:
            return {"weight": parameter(f"{name}/weight", kernel_size, kernel_size, output_channels, input_channels), "bias": parameter(f"{name}/bias", output_channels)}

        def down_block(name: str, input_channels: int) -> dict:
            return {
                "conv1": conv(f"{name}/conv1", input_channels, channel_size, 3),
                "conv21": conv(f"{name}/conv21", input_channels + channel_size, channel_size, 1),
                "conv22": conv(f"{name}/conv22", channel_size, channel_size, 3),
                "conv31": conv(f"{name}/conv31", input_channels + 2 * channel_size, channel_size, 1),
                "conv32": conv(f"{name}/conv32", channel_size, channel_size, 3),
            }

        def up_block(name: str) -> dict:
            return {
                "conv11": conv(f"{name}/conv11", 2 * channel_size, channel_size, 1),
                "conv12": conv(f"{name}/conv12", channel_size, channel_size, 3),
                "conv21": conv(f"{name}/conv21", 3 * channel_size, channel_size, 1),
                "conv22": conv(f"{name}/conv22", channel_size, channel_size, 3),
            }

        self.down_blocks = tuple(down_block(f"down/{index}", num_channels if index == 0 else channel_size) for index in range(self._NUM_DOWN_BLOCKS))
        self.up_blocks = tuple(up_block(f"up/{index}") for index in range(self._NUM_DOWN_BLOCKS - 1))
        self.classifier = conv("classifier", channel_size, num_classes, 1)

    @staticmethod
    def _conv(x: MeshTensorDescriptor, parameters: dict) -> MeshTensorDescriptor:
        kernel_size = parameters["weight"].shape[0]
        return mesh_conv2d(x, parameters["weight"], parameters["bias"], padding=kernel_size // 2)

    def _leaky_relu(self, x: MeshTensorDescriptor) -> MeshTensorDescriptor:
        # max(x, a * x) == a * x + (1 - a) * max(x, 0) for 0 <= a < 1.
        return mesh_add(mesh_scale(x, self.leaky_slope), mesh_scale(mesh_relu(x), 1.0 - self.leaky_slope))

    @staticmethod
    def _resize(x: MeshTensorDescriptor, height: int, width: int) -> MeshTensorDescriptor:
        output = mesh_tensor(x.shape[0], height, width, x.shape[-1], tile_shape=x.tile_shape, dtype=x.dtype)
        return mesh_store(x, output)

    def _down(self, x: MeshTensorDescriptor, parameters: dict) -> MeshTensorDescriptor:
        # The channel_size operand goes first: mesh_cat rejects a later operand that
        # starts off a tile boundary and crosses one, and the 1x1 convs are order-agnostic.
        first = self._leaky_relu(self._conv(x, parameters["conv1"]))
        merged = mesh_cat((first, x), dim=-1)
        second = self._leaky_relu(self._conv(self._conv(merged, parameters["conv21"]), parameters["conv22"]))
        merged = mesh_cat((second, merged), dim=-1)
        return self._leaky_relu(self._conv(self._conv(merged, parameters["conv31"]), parameters["conv32"]))

    def _up(self, x: MeshTensorDescriptor, skip: MeshTensorDescriptor, parameters: dict) -> MeshTensorDescriptor:
        # Odd encoder sizes floor while pooling, so upsample to the skip size rather than by two.
        merged = mesh_cat((self._resize(x, skip.shape[1], skip.shape[2]), skip), dim=-1)
        first = self._leaky_relu(self._conv(self._conv(merged, parameters["conv11"]), parameters["conv12"]))
        merged = mesh_cat((first, merged), dim=-1)
        return self._leaky_relu(self._conv(self._conv(merged, parameters["conv21"]), parameters["conv22"]))

    def forward(self, x: MeshTensorDescriptor) -> MeshTensorDescriptor:
        if not isinstance(x, MeshTensorDescriptor):
            raise TypeError(f"x must be a MeshTensorDescriptor, got {type(x).__name__}.")
        expected = (self.image_size[0], self.image_size[1], self.num_channels)
        if len(x.shape) != 4 or x.shape[1:] != expected:
            raise ValueError(f"RITNet expects NHWC input shape [batch, {expected[0]}, {expected[1]}, {expected[2]}], got {x.shape}.")
        if x.dtype != self.classifier["weight"].dtype:
            raise ValueError("RITNet input dtype must match the model parameter dtype.")
        skips = []
        for index, parameters in enumerate(self.down_blocks):
            x = self._down(mesh_avg_pool2d(x, kernel_size=2, stride=2) if index else x, parameters)
            skips.append(x)
        x = skips.pop()
        for parameters in self.up_blocks:
            x = self._up(x, skips.pop(), parameters)
        return self._conv(x, self.classifier)

    def image_shape(self) -> tuple[int, int, int, int]:
        return (1, self.image_size[0], self.image_size[1], self.num_channels)
