from neuromta.system.software.api import *
from neuromta.system.software.api.common import _mesh_device_op_method
from neuromta.system.software.utils.descriptor import MeshKernelDescriptor, MeshKernelType


__all__ = [
    "MeshNetworkBase",
]


class MeshNetworkBase:
    def __init__(self):
        pass

    def _init_graph(self, image_size):
        """Initialize explicitly requested vision graph parameters and diagnostics."""
        image_size = (image_size, image_size) if isinstance(image_size, int) else tuple(image_size)
        if len(image_size) != 2 or any(isinstance(n, bool) or not isinstance(n, int) or n < 32 or n % 32 for n in image_size):
            raise ValueError("image_size must contain two positive multiples of 32.")
        context = get_global_mesh_device_context()
        if context is None:
            raise RuntimeError("The model must be constructed within a MeshDeviceRuntimeContext.")
        self.image_size = image_size
        self.tile_shape = context.default_tile_shape
        self.dtype = context.default_dtype
        self.parameter_namespace = f"{type(self).__module__}.{type(self).__qualname__}:{id(self):x}"
        self.parameters = {}
        self._test_params = {"stage_shapes": {}}

    def _parameter(self, name, *shape, tile_shape=None):
        tile = self.tile_shape[-min(len(shape), 2):] if tile_shape is None else tile_shape
        tensor = MeshTensorDescriptor(shape, tile, self.dtype, tensor_type=MeshTensorType.WEIGHT)
        tensor.parameter_id = f"{self.parameter_namespace}/{name}"
        self.parameters[name] = tensor
        return tensor

    def _conv_parameters(self, name, inputs, outputs, kernel=3, groups=1, bias=True):
        kernel = (kernel, kernel) if isinstance(kernel, int) else tuple(kernel)
        return {"weight": self._parameter(f"{name}/weight", *kernel, outputs, inputs // groups),
                "bias": self._parameter(f"{name}/bias", outputs) if bias else None, "groups": groups}

    def _linear_parameters(self, name, inputs, outputs):
        return {"weight": self._parameter(f"{name}/weight", outputs, inputs), "bias": self._parameter(f"{name}/bias", outputs)}

    def _norm_parameters(self, name, channels):
        return self._parameter(f"{name}/scale", channels), self._parameter(f"{name}/shift", channels)

    @staticmethod
    def _conv(x, parameters, stride=1, dilation=1, same=False):
        """Apply a convolution, including explicit TensorFlow SAME_UPPER geometry."""
        kh, kw = parameters["weight"].shape[:2]
        if same:
            ph = max(0, ((x.shape[1] + stride - 1) // stride - 1) * stride + dilation * (kh - 1) + 1 - x.shape[1])
            pw = max(0, ((x.shape[2] + stride - 1) // stride - 1) * stride + dilation * (kw - 1) + 1 - x.shape[2])
            padding = (ph // 2, ph - ph // 2, pw // 2, pw - pw // 2)
        else:
            padding = (dilation * (kh // 2),) * 2 + (dilation * (kw // 2),) * 2
        return mesh_conv2d(x, parameters["weight"], parameters["bias"], stride=stride, padding=padding, dilation=dilation, groups=parameters["groups"])

    @staticmethod
    def _linear(x, parameters):
        return mesh_linear(x, parameters["weight"], parameters["bias"])

    @staticmethod
    @_mesh_device_op_method
    def _reindex(x, shape, operation="logical_reshape", tile_shape=None, **geometry):
        """Copy logical coordinates, preserving values across storage tile tails."""
        output = MeshTensorDescriptor(tuple(shape), x.tile_shape[-min(len(shape), 2):] if tile_shape is None else tile_shape, x.dtype)
        return MeshKernelDescriptor(MeshKernelType.MEMCOPY, [x], [output]).set_kwargs(operation=operation, **geometry), output

    @staticmethod
    @_mesh_device_op_method
    def _cat(tensors, dim=-1):
        axis = dim % len(tensors[0].shape)
        shape = list(tensors[0].shape)
        shape[axis] = sum(t.shape[axis] for t in tensors)
        output = MeshTensorDescriptor(tuple(shape), tensors[0].tile_shape, tensors[0].dtype)
        return MeshKernelDescriptor(MeshKernelType.MEMCOPY, list(tensors), [output]).set_kwargs(operation="concatenate", axis=axis), output

    @classmethod
    def _slice_channels(cls, x, start, length):
        return cls._reindex(x, x.shape[:-1] + (length,), "slice", offsets=(0,) * (len(x.shape) - 1) + (start,))

    @classmethod
    def _permute_copy(cls, x, dims, tile_shape=None):
        return cls._reindex(x, tuple(x.shape[i] for i in dims), "permute", tile_shape=tile_shape, dims=tuple(dims))

    def _record(self, name, tensor):
        self._test_params["stage_shapes"][name] = tensor.shape
        return tensor

    def _check_image(self, x):
        if not isinstance(x, MeshTensorDescriptor):
            raise TypeError("Model input must be a MeshTensorDescriptor.")
        if len(x.shape) != 4 or x.shape[1:] != self.image_size + (3,) or x.dtype != self.dtype:
            raise ValueError(f"Expected NHWC input (batch, {self.image_size[0]}, {self.image_size[1]}, 3) with model dtype.")

    def image_shape(self):
        return (1,) + self.image_size + (3,)

    
