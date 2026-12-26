from itertools import count

from neuromta.system.software.api import *
from neuromta.system.software.nn.common import MeshNetworkBase


__all__ = ["HandShapePose"]


# An object address may be reused after garbage collection; weights must stay per instance.
_INSTANCE_IDS = count()


class HandShapePose(MeshNetworkBase):
    """Stacked hourglass, mesh Graph CNN and linear 3D joint regressor (Ge et al., CVPR 2019).

    Batch normalization is folded into its neighbors and dropout is disabled. No
    sparse operator exists, so each Laplacian product is a dense mesh_matmul: the
    result is unchanged, but the modeled work scales with the full matrix size.
    """

    _HOURGLASS_DEPTH = 4
    _RESIDUALS_PER_MODULE = 2
    _NUM_ENCODER_REGIONS = 4
    _CHEBYSHEV_ORDER = 3
    _COARSE_VERTICES, _MID_VERTICES, _FINE_VERTICES = 80, 320, 1280
    _COARSE_FEATURES = 64
    _HIDDEN_FEATURES = 512
    # Stem stride 4 followed by four encoder poolings.
    _IMAGE_STRIDE = 64

    def __init__(self, image_size: int | tuple[int, int]=128, num_joints: int=21, num_stacks: int=2, num_features: int=128, num_channels: int=3):
        super().__init__()
        self.image_size = (image_size, image_size) if isinstance(image_size, int) and not isinstance(image_size, bool) else tuple(image_size)
        values = {"num_joints": num_joints, "num_stacks": num_stacks, "num_features": num_features, "num_channels": num_channels}
        if len(self.image_size) != 2 or any(not isinstance(value, int) or isinstance(value, bool) or value <= 0 or value % self._IMAGE_STRIDE for value in self.image_size):
            raise ValueError(f"image_size must contain two positive multiples of {self._IMAGE_STRIDE}.")
        if any(not isinstance(value, int) or isinstance(value, bool) or value <= 0 for value in values.values()):
            raise ValueError(f"HandShapePose dimensions must be positive integers: {values}")
        if num_features % 2:
            raise ValueError("num_features must be even for bottleneck residuals.")
        context = get_global_mesh_device_context()
        if context is None:
            raise RuntimeError("HandShapePose must be constructed within a MeshDeviceRuntimeContext.")
        self.num_joints = num_joints
        self.num_stacks = num_stacks
        self.num_features = num_features
        self.num_channels = num_channels
        self.tile_shape = context.default_tile_shape
        parameter_namespace = f"{type(self).__module__}.{type(self).__qualname__}:{next(_INSTANCE_IDS)}"

        def parameter(name: str, *shape: int) -> MeshTensorDescriptor:
            tensor = MeshTensorDescriptor(shape=shape, tile_shape=self.tile_shape[-min(len(self.tile_shape), len(shape)):], dtype=context.default_dtype, tensor_type=MeshTensorType.WEIGHT)
            tensor.parameter_id = f"{parameter_namespace}/{name}"
            return tensor

        def conv(name: str, input_channels: int, output_channels: int, kernel_size: int) -> dict:
            return {"weight": parameter(f"{name}/weight", kernel_size, kernel_size, output_channels, input_channels), "bias": parameter(f"{name}/bias", output_channels)}

        def linear(name: str, input_features: int, output_features: int) -> dict:
            return {"weight": parameter(f"{name}/weight", output_features, input_features), "bias": parameter(f"{name}/bias", output_features)}

        def residual(name: str, input_channels: int, output_channels: int) -> dict:
            hidden = output_channels // 2
            return {
                "conv1": conv(f"{name}/conv1", input_channels, hidden, 1),
                "conv2": conv(f"{name}/conv2", hidden, hidden, 3),
                "conv3": conv(f"{name}/conv3", hidden, output_channels, 1),
                "skip": None if input_channels == output_channels else conv(f"{name}/skip", input_channels, output_channels, 1),
            }

        def module(name: str) -> tuple[dict, ...]:
            return tuple(residual(f"{name}/{index}", num_features, num_features) for index in range(self._RESIDUALS_PER_MODULE))

        def hourglass(name: str, depth: int) -> dict:
            return {
                "upper": module(f"{name}/upper"),
                "lower": module(f"{name}/lower"),
                "inner": hourglass(f"{name}/inner", depth - 1) if depth > 1 else None,
                "bottom": None if depth > 1 else module(f"{name}/bottom"),
                "return": module(f"{name}/return"),
            }

        def stack(name: str, last: bool) -> dict:
            return {
                "hourglass": hourglass(f"{name}/hourglass", self._HOURGLASS_DEPTH),
                "residuals": module(f"{name}/residuals"),
                "feature": conv(f"{name}/feature", num_features, num_features, 1),
                "heatmap": conv(f"{name}/heatmap", num_features, num_joints, 1),
                "merge_feature": None if last else conv(f"{name}/merge_feature", num_features, num_features, 1),
                "merge_heatmap": None if last else conv(f"{name}/merge_heatmap", num_joints, num_features, 1),
            }

        def graph_conv(name: str, input_features: int, output_features: int) -> dict:
            return linear(name, self._CHEBYSHEV_ORDER * input_features, output_features)

        self.stem_conv = conv("stem/conv", num_channels, 64, 7)
        self.stem_residuals = (residual("stem/0", 64, 128), residual("stem/1", 128, 128), residual("stem/2", 128, num_features))
        self.stacks = tuple(stack(f"stacks/{index}", index == num_stacks - 1) for index in range(num_stacks))
        self.encoder_heatmap = conv("encoder/heatmap", num_joints, num_features, 1)
        self.encoder_feature = conv("encoder/feature", num_features, num_features, 1)
        self.encoder_regions = tuple(module(f"encoder/regions/{index}") for index in range(self._NUM_ENCODER_REGIONS))
        self.latent_features = (self.image_size[0] // self._IMAGE_STRIDE) * (self.image_size[1] // self._IMAGE_STRIDE) * num_features
        coarse_features = self._COARSE_VERTICES * self._COARSE_FEATURES
        self.mesh_fc1 = linear("mesh/fc1", self.latent_features, self._HIDDEN_FEATURES)
        self.mesh_fc2 = linear("mesh/fc2", self._HIDDEN_FEATURES, coarse_features)
        # The hand topology is fixed; only the rescaled Laplacians' dense footprint is modeled.
        self.mid_laplacian = parameter("graph/laplacian_mid", self._MID_VERTICES, self._MID_VERTICES)
        self.fine_laplacian = parameter("graph/laplacian_fine", self._FINE_VERTICES, self._FINE_VERTICES)
        self.mesh_mid = (graph_conv("mesh/mid/0", self._COARSE_FEATURES, 64), graph_conv("mesh/mid/1", 64, 32))
        self.mesh_fine = (graph_conv("mesh/fine/0", 32, 32), graph_conv("mesh/fine/1", 32, 3))
        self.pose_fine = (graph_conv("pose/fine/0", 3, 32), graph_conv("pose/fine/1", 32, 32))
        self.pose_mid = (graph_conv("pose/mid/0", 32, 64), graph_conv("pose/mid/1", 64, 64))
        self.pose_fc1 = linear("pose/fc1", coarse_features, self._HIDDEN_FEATURES)
        self.pose_fc2 = linear("pose/fc2", self._HIDDEN_FEATURES, 3 * num_joints)

    @staticmethod
    def _conv(x: MeshTensorDescriptor, parameters: dict, stride: int=1) -> MeshTensorDescriptor:
        kernel_size = parameters["weight"].shape[0]
        return mesh_conv2d(x, parameters["weight"], parameters["bias"], stride=stride, padding=kernel_size // 2)

    @staticmethod
    def _linear(x: MeshTensorDescriptor, parameters: dict) -> MeshTensorDescriptor:
        return mesh_linear(x, parameters["weight"], parameters["bias"])

    @classmethod
    def _residual(cls, x: MeshTensorDescriptor, parameters: dict) -> MeshTensorDescriptor:
        output = cls._conv(mesh_relu(x), parameters["conv1"])
        output = cls._conv(mesh_relu(output), parameters["conv2"])
        output = cls._conv(mesh_relu(output), parameters["conv3"])
        skip = x if parameters["skip"] is None else cls._conv(x, parameters["skip"])
        return mesh_add(skip, output)

    @classmethod
    def _module(cls, x: MeshTensorDescriptor, residuals: tuple[dict, ...]) -> MeshTensorDescriptor:
        for parameters in residuals:
            x = cls._residual(x, parameters)
        return x

    @staticmethod
    def _resize_image(x: MeshTensorDescriptor, height: int, width: int) -> MeshTensorDescriptor:
        return mesh_store(x, mesh_tensor(x.shape[0], height, width, x.shape[-1], tile_shape=x.tile_shape, dtype=x.dtype))

    @staticmethod
    def _resize_vertices(x: MeshTensorDescriptor, vertices: int) -> MeshTensorDescriptor:
        return mesh_store(x, mesh_tensor(x.shape[0], vertices, x.shape[-1], tile_shape=x.tile_shape, dtype=x.dtype))

    @classmethod
    def _hourglass(cls, x: MeshTensorDescriptor, parameters: dict) -> MeshTensorDescriptor:
        upper = cls._module(x, parameters["upper"])
        lower = cls._module(mesh_max_pool2d(x, 2, 2), parameters["lower"])
        lower = cls._hourglass(lower, parameters["inner"]) if parameters["inner"] is not None else cls._module(lower, parameters["bottom"])
        lower = cls._module(lower, parameters["return"])
        return mesh_add(upper, cls._resize_image(lower, upper.shape[1], upper.shape[2]))

    def _flatten(self, x: MeshTensorDescriptor, features: int) -> MeshTensorDescriptor:
        return mesh_store(x, mesh_tensor(x.shape[0], features, tile_shape=(1, self.tile_shape[-1]), dtype=x.dtype))

    @classmethod
    def _graph_conv(cls, x: MeshTensorDescriptor, laplacian: MeshTensorDescriptor, parameters: dict, activation: bool) -> MeshTensorDescriptor:
        first = mesh_matmul(laplacian, x)
        second = mesh_sub(mesh_scale(mesh_matmul(laplacian, first), 2.0), x)
        output = cls._linear(mesh_cat((x, first, second), dim=-1), parameters)
        return mesh_relu(output) if activation else output

    @staticmethod
    def _pool_vertices(x: MeshTensorDescriptor, factor: int=4) -> MeshTensorDescriptor:
        return mesh_squeeze(mesh_max_pool2d(mesh_unsqueeze(x, 2), (factor, 1), (factor, 1)), 2)

    def _backbone(self, x: MeshTensorDescriptor) -> tuple[MeshTensorDescriptor, list[MeshTensorDescriptor]]:
        x = mesh_relu(self._conv(x, self.stem_conv, stride=2))
        x = self._residual(x, self.stem_residuals[0])
        x = mesh_max_pool2d(x, 2, 2)
        x = self._residual(x, self.stem_residuals[1])
        x = self._residual(x, self.stem_residuals[2])
        heatmap, encodings = None, []
        for parameters in self.stacks:
            features = self._module(self._hourglass(x, parameters["hourglass"]), parameters["residuals"])
            features = mesh_relu(self._conv(features, parameters["feature"]))
            heatmap = self._conv(features, parameters["heatmap"])
            if parameters["merge_feature"] is None:
                encodings.append(features)
            else:
                x = mesh_add(mesh_add(x, self._conv(features, parameters["merge_feature"])), self._conv(heatmap, parameters["merge_heatmap"]))
                encodings.append(x)
        return heatmap, encodings

    def _encode(self, heatmap: MeshTensorDescriptor, encodings: list[MeshTensorDescriptor]) -> MeshTensorDescriptor:
        x = mesh_add(self._conv(heatmap, self.encoder_heatmap), self._conv(encodings[-1], self.encoder_feature))
        if len(encodings) > 1:
            x = mesh_add(x, encodings[-2])
        for residuals in self.encoder_regions:
            x = mesh_max_pool2d(self._module(x, residuals), 2, 2)
        return self._flatten(x, self.latent_features)

    def _decode_mesh(self, latent: MeshTensorDescriptor) -> MeshTensorDescriptor:
        x = self._linear(mesh_relu(self._linear(latent, self.mesh_fc1)), self.mesh_fc2)
        x = mesh_store(x, mesh_tensor(x.shape[0], self._COARSE_VERTICES, self._COARSE_FEATURES, tile_shape=(1,) + self.tile_shape, dtype=x.dtype))
        x = self._resize_vertices(x, self._MID_VERTICES)
        for parameters in self.mesh_mid:
            x = self._graph_conv(x, self.mid_laplacian, parameters, True)
        x = self._resize_vertices(x, self._FINE_VERTICES)
        x = self._graph_conv(x, self.fine_laplacian, self.mesh_fine[0], True)
        return self._graph_conv(x, self.fine_laplacian, self.mesh_fine[1], False)

    def _regress_joints(self, mesh: MeshTensorDescriptor) -> MeshTensorDescriptor:
        x = mesh
        for parameters in self.pose_fine:
            x = self._graph_conv(x, self.fine_laplacian, parameters, False)
        x = self._pool_vertices(x)
        for parameters in self.pose_mid:
            x = self._graph_conv(x, self.mid_laplacian, parameters, False)
        x = self._flatten(self._pool_vertices(x), self._COARSE_VERTICES * self._COARSE_FEATURES)
        return self._linear(self._linear(x, self.pose_fc1), self.pose_fc2)

    def forward(self, x: MeshTensorDescriptor) -> tuple[MeshTensorDescriptor, MeshTensorDescriptor, MeshTensorDescriptor]:
        """Return the last heatmap, the 1280-vertex mesh and the 3D joint vector."""
        if not isinstance(x, MeshTensorDescriptor):
            raise TypeError(f"x must be a MeshTensorDescriptor, got {type(x).__name__}.")
        expected = (self.image_size[0], self.image_size[1], self.num_channels)
        if len(x.shape) != 4 or x.shape[1:] != expected:
            raise ValueError(f"HandShapePose expects NHWC input shape [batch, {expected[0]}, {expected[1]}, {expected[2]}], got {x.shape}.")
        if x.dtype != self.stem_conv["weight"].dtype:
            raise ValueError("HandShapePose input dtype must match the model parameter dtype.")
        heatmap, encodings = self._backbone(x)
        mesh = self._decode_mesh(self._encode(heatmap, encodings))
        return heatmap, mesh, self._regress_joints(mesh)

    def image_shape(self) -> tuple[int, int, int, int]:
        return (1, self.image_size[0], self.image_size[1], self.num_channels)
