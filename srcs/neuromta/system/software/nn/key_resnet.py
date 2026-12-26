"""Honk res8-narrow inference graph for precomputed MFCC features."""

from neuromta.system.software.api import *
from neuromta.system.software.nn.common import MeshNetworkBase


__all__ = ["KeyResNet", "KeyRes8Narrow"]


class KeyResNet(MeshNetworkBase):
    """Seven 19-channel convolutions with the reference residual/BN ordering."""

    def __init__(self, variant="res8-narrow", num_classes=12):
        super().__init__()
        if variant != "res8-narrow":
            raise ValueError("KeyResNet currently supports only variant='res8-narrow'.")
        if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes < 1:
            raise ValueError("num_classes must be a positive integer.")
        context = get_global_mesh_device_context()
        if context is None:
            raise RuntimeError("KeyResNet must be constructed within a MeshDeviceRuntimeContext.")
        self.variant = variant
        self.num_classes = num_classes
        namespace = f"{type(self).__module__}.{type(self).__qualname__}:{id(self):x}"

        def parameter(name, shape):
            tile = context.default_tile_shape[-min(len(shape), len(context.default_tile_shape)):]
            tensor = MeshTensorDescriptor(shape, tile, context.default_dtype, tensor_type=MeshTensorType.WEIGHT)
            tensor.parameter_id = f"{namespace}/{name}"
            return tensor

        self.convolutions = tuple(parameter(f"conv{i}/weight", (3, 3, 19, 1 if i == 0 else 19)) for i in range(7))
        # affine=False still needs the running-statistics scale/shift at inference.
        self.bn_parameters = tuple((parameter(f"bn{i}/scale", (19,)), parameter(f"bn{i}/shift", (19,))) for i in range(1, 7))
        self.output_weight = parameter("output/weight", (num_classes, 19))
        self.output_bias = parameter("output/bias", (num_classes,))

    @staticmethod
    def feature_shape():
        """Return the default NHWC MFCC input profile."""
        return (1, 98, 40, 1)

    def forward(self, features):
        """Construct logits without waveform preprocessing or softmax."""
        if not isinstance(features, MeshTensorDescriptor):
            raise TypeError("KeyResNet features must be a MeshTensorDescriptor.")
        if len(features.shape) != 4 or features.shape[1:] != (98, 40, 1):
            raise ValueError("KeyResNet expects NHWC features with shape (batch, 98, 40, 1).")
        if features.dtype != self.convolutions[0].dtype:
            raise ValueError("KeyResNet features and parameters must have the same dtype.")
        x = features
        for index, weight in enumerate(self.convolutions):
            y = mesh_relu(mesh_conv2d(x, weight, padding=1))
            if index == 0:
                y = mesh_avg_pool2d(y, kernel_size=(4, 3), stride=(4, 3))
                residual = y
            if index > 0 and index % 2 == 0:
                x = mesh_add(y, residual)
                # The next skip starts at the sum, before this block's BN.
                residual = x
            else:
                x = y
            if index > 0:
                x = mesh_batch_norm_inference(x, *self.bn_parameters[index - 1])
        x = mesh_avg_pool2d(x, kernel_size=(24, 13), stride=(24, 13))
        # Each pooled batch occupies one spatial tile; flatten its padding too.
        x = MeshTensorDescriptor((x.shape[0], 19), (1, x.get_tile_numel()), x.dtype).bind_view(x, "reshape")
        return mesh_linear(x, self.output_weight, self.output_bias)


class KeyRes8Narrow(KeyResNet):
    def __init__(self, num_classes=12):
        super().__init__("res8-narrow", num_classes)
