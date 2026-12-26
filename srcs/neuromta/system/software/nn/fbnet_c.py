from itertools import count

from neuromta.system.software.api import *
from neuromta.system.software.nn.common import MeshNetworkBase


__all__ = ["FBNetC"]


# An object address may be reused after garbage collection; weights must stay per instance.
_INSTANCE_IDS = count()


class FBNetC(MeshNetworkBase):
    """FBNet-C from Meta's mobile-vision, with batch normalization folded into its convolutions."""

    # Repeats, kernel size, stride, expansion and output channels of each block group.
    _STAGES = (
        ((1, 3, 1, 1, 16),),
        ((1, 3, 2, 6, 24), (2, 3, 1, 1, 24)),
        ((1, 5, 2, 6, 32), (1, 5, 1, 3, 32), (1, 5, 1, 6, 32), (1, 3, 1, 6, 32)),
        ((1, 5, 2, 6, 64), (1, 5, 1, 3, 64), (2, 5, 1, 6, 64)),
        ((3, 5, 1, 6, 112), (1, 5, 1, 3, 112)),
        ((4, 5, 2, 6, 184),),
        ((1, 3, 1, 6, 352),),
    )

    def __init__(self, image_size: int | tuple[int, int]=(100, 160), num_outputs: int=3, num_channels: int=3, num_features: int=1984):
        super().__init__()
        self.image_size = (image_size, image_size) if isinstance(image_size, int) and not isinstance(image_size, bool) else tuple(image_size)
        values = {"num_outputs": num_outputs, "num_channels": num_channels, "num_features": num_features}
        if len(self.image_size) != 2 or any(not isinstance(value, int) or isinstance(value, bool) or value <= 0 for value in self.image_size):
            raise ValueError("image_size must contain two positive integers.")
        if any(not isinstance(value, int) or isinstance(value, bool) or value <= 0 for value in values.values()):
            raise ValueError(f"FBNetC dimensions must be positive integers: {values}")
        context = get_global_mesh_device_context()
        if context is None:
            raise RuntimeError("FBNetC must be constructed within a MeshDeviceRuntimeContext.")
        self.num_outputs = num_outputs
        self.num_channels = num_channels
        self.tile_shape = context.default_tile_shape
        parameter_namespace = f"{type(self).__module__}.{type(self).__qualname__}:{next(_INSTANCE_IDS)}"

        def parameter(name: str, *shape: int) -> MeshTensorDescriptor:
            tensor = MeshTensorDescriptor(shape=shape, tile_shape=self.tile_shape[-min(len(self.tile_shape), len(shape)):], dtype=context.default_dtype, tensor_type=MeshTensorType.WEIGHT)
            tensor.parameter_id = f"{parameter_namespace}/{name}"
            return tensor

        def conv(name: str, input_channels: int, output_channels: int, kernel_size: int, groups: int=1) -> dict:
            return {"weight": parameter(f"{name}/weight", kernel_size, kernel_size, output_channels, input_channels // groups), "bias": parameter(f"{name}/bias", output_channels), "groups": groups}

        input_channels = 16
        self.stem = conv("stem", num_channels, input_channels, 3)
        blocks = []
        for stage_index, stage in enumerate(self._STAGES):
            for group_index, (repeats, kernel_size, stride, expansion, output_channels) in enumerate(stage):
                for repeat in range(repeats):
                    name = f"stages/{stage_index}/{group_index}/{repeat}"
                    expanded = input_channels * expansion
                    block_stride = stride if repeat == 0 else 1
                    blocks.append({
                        "expand": None if expanded == input_channels else conv(f"{name}/expand", input_channels, expanded, 1),
                        "depthwise": conv(f"{name}/depthwise", expanded, expanded, kernel_size, expanded),
                        "project": conv(f"{name}/project", expanded, output_channels, 1),
                        "stride": block_stride,
                        "residual": block_stride == 1 and input_channels == output_channels,
                    })
                    input_channels = output_channels
        self.blocks = tuple(blocks)
        self.head = conv("head", input_channels, num_features, 1)
        self.classifier = conv("classifier", num_features, num_outputs, 1)

    @staticmethod
    def _conv(x: MeshTensorDescriptor, parameters: dict, stride: int=1) -> MeshTensorDescriptor:
        kernel_size = parameters["weight"].shape[0]
        return mesh_conv2d(x, parameters["weight"], parameters["bias"], stride=stride, padding=kernel_size // 2, groups=parameters["groups"])

    @classmethod
    def _block(cls, x: MeshTensorDescriptor, parameters: dict) -> MeshTensorDescriptor:
        output = x if parameters["expand"] is None else mesh_relu(cls._conv(x, parameters["expand"]))
        output = mesh_relu(cls._conv(output, parameters["depthwise"], stride=parameters["stride"]))
        output = cls._conv(output, parameters["project"])
        return mesh_add(x, output) if parameters["residual"] else output

    def forward(self, x: MeshTensorDescriptor) -> MeshTensorDescriptor:
        if not isinstance(x, MeshTensorDescriptor):
            raise TypeError(f"x must be a MeshTensorDescriptor, got {type(x).__name__}.")
        expected = (self.image_size[0], self.image_size[1], self.num_channels)
        if len(x.shape) != 4 or x.shape[1:] != expected:
            raise ValueError(f"FBNetC expects NHWC input shape [batch, {expected[0]}, {expected[1]}, {expected[2]}], got {x.shape}.")
        if x.dtype != self.stem["weight"].dtype:
            raise ValueError("FBNetC input dtype must match the model parameter dtype.")
        x = mesh_relu(self._conv(x, self.stem, stride=2))
        for block in self.blocks:
            x = self._block(x, block)
        x = mesh_relu(self._conv(x, self.head))
        x = mesh_avg_pool2d(x, kernel_size=(x.shape[1], x.shape[2]), stride=(x.shape[1], x.shape[2]))
        x = self._conv(x, self.classifier)
        output = mesh_tensor(x.shape[0], self.num_outputs, tile_shape=(1, self.tile_shape[-1]), dtype=x.dtype)
        return mesh_store(x, output)

    def image_shape(self) -> tuple[int, int, int, int]:
        return (1, self.image_size[0], self.image_size[1], self.num_channels)
