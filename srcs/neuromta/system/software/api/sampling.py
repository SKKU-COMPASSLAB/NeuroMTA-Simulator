"""Static NHWC image sampling without runtime image values."""

from numbers import Integral

from neuromta.system.software.api.common import _mesh_device_op_method, _require_tensor
from neuromta.system.software.utils.descriptor import MeshTensorDescriptor
from neuromta.system.software.utils.kernel import MESH_KERNEL_MEMCOPY, MESH_KERNEL_ELEMENTWISE

__all__ = ["mesh_interpolate"]


@_mesh_device_op_method
def mesh_interpolate(x, size, mode="nearest", align_corners=None, coordinate_mode=None):
    """Resize NHWC H/W with explicit nearest or bilinear coordinate semantics."""
    x = _require_tensor(x, "x")
    size = tuple(size)
    if len(x.shape) != 4 or len(size) != 2 or any(isinstance(n, bool) or not isinstance(n, Integral) or n < 1 for n in size):
        raise ValueError("mesh_interpolate requires NHWC input and two positive integer output dimensions.")
    if align_corners is not None and not isinstance(align_corners, bool):
        raise TypeError("align_corners must be bool or None.")
    if mode == "nearest":
        if align_corners is not None or coordinate_mode not in (None, "asymmetric"):
            raise ValueError("Nearest resize supports only asymmetric coordinates and align_corners=None.")
        coordinate_mode = "asymmetric"
    elif mode == "bilinear":
        if coordinate_mode is None:
            coordinate_mode = "align_corners" if align_corners else "half_pixel"
        if coordinate_mode not in ("asymmetric", "half_pixel", "align_corners"):
            raise ValueError("Unsupported bilinear coordinate mode.")
        if align_corners is not None and align_corners != (coordinate_mode == "align_corners"):
            raise ValueError("align_corners conflicts with coordinate_mode.")
    else:
        raise ValueError("mesh_interpolate supports only nearest and bilinear modes.")
    output = MeshTensorDescriptor((x.shape[0], size[0], size[1], x.shape[-1]), x.tile_shape, x.dtype)
    if mode == "nearest":
        kernel = MESH_KERNEL_MEMCOPY(x, output, operation="nearest_resize", coordinate_mode=coordinate_mode)
    else:
        kernel = MESH_KERNEL_ELEMENTWISE(x, output, operation="bilinear_resize", coordinate_mode=coordinate_mode)
    return kernel, output
