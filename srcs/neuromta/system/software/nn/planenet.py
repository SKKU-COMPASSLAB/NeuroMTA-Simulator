"""PlaneNet's dilated neural core, excluding CRF and auxiliary export heads."""

from neuromta.system.software.api import *
from neuromta.system.software.nn.common import MeshNetworkBase

__all__ = ["PlaneNet"]


class PlaneNet(MeshNetworkBase):
    # Blocks, bottleneck channels, output channels, first stride, dilation.
    RESIDUAL_STAGES = ((3, 64, 256, 1, 1), (4, 128, 512, 2, 1), (23, 256, 1024, 1, 2), (3, 512, 2048, 1, 4))

    def __init__(self, image_size=(192, 256), num_planes=10):
        super().__init__()
        if isinstance(num_planes, bool) or not isinstance(num_planes, int) or num_planes < 1:
            raise ValueError("num_planes must be a positive integer.")
        self._init_graph(image_size)
        if any(size % 64 for size in self.image_size):
            raise ValueError("PlaneNet image dimensions must be multiples of 64 for the fixed 1/2/4/8 pyramid.")
        self.num_planes = num_planes
        # Direct Conv->BN chains use inference-folded parameters.
        self.stem = self._conv_parameters("degridding/conv1", 3, 16, 7)
        self.downsample = []
        channels = 16
        for index, output in enumerate((16, 32)):
            name = f"degridding/downsample{index + 1}"
            self.downsample.append({"first": self._conv_parameters(f"{name}/first", channels, output),
                                    "second": self._conv_parameters(f"{name}/second", output, output),
                                    "shortcut": self._conv_parameters(f"{name}/shortcut", channels, output, 1)})
            channels = output
        self.stages = []
        for stage, (repeats, inner, output, stride, dilation) in enumerate(self.RESIDUAL_STAGES, 2):
            blocks = []
            for index in range(repeats):
                name = f"res{stage}/{index}"
                blocks.append({"reduce": self._conv_parameters(f"{name}/reduce", channels, inner, 1),
                               "spatial": self._conv_parameters(f"{name}/spatial", inner, inner),
                               "expand": self._conv_parameters(f"{name}/expand", inner, output, 1),
                               "shortcut": self._conv_parameters(f"{name}/shortcut", channels, output, 1) if index == 0 else None,
                               "stride": stride if index == 0 else 1, "dilation": dilation})
                channels = output
            self.stages.append(tuple(blocks))
        self.stages = tuple(self.stages)
        self.pyramid = tuple(self._conv_parameters(f"pyramid/{i}", 2048, 512, 1) for i in range(4))
        self.plane_fc = self._linear_parameters("plane_fc", 2048, 3 * num_planes)
        self.fusion = self._conv_parameters("segmentation/fusion", 4096, 512)
        self.plane_logits = self._conv_parameters("segmentation/planes", 512, num_planes, 1)
        self.non_plane_mask = self._conv_parameters("segmentation/non_plane", 512, 1, 1)
        self.non_plane_depth = self._conv_parameters("depth/non_plane", 512, 1, 1)

    def _backbone(self, x):
        x = mesh_relu(self._conv(x, self.stem, same=True))
        for block in self.downsample:
            skip = self._conv(x, block["shortcut"], stride=2, same=True)
            y = mesh_relu(self._conv(x, block["first"], same=True))
            x = mesh_relu(mesh_add(self._conv(y, block["second"], stride=2, same=True), skip))
        self._record("pool1", x)
        for stage, blocks in enumerate(self.stages, 2):
            for block in blocks:
                skip = x if block["shortcut"] is None else self._conv(x, block["shortcut"], stride=block["stride"], same=True)
                y = mesh_relu(self._conv(x, block["reduce"], stride=block["stride"], same=True))
                y = mesh_relu(self._conv(y, block["spatial"], dilation=block["dilation"], same=True))
                x = mesh_relu(mesh_add(self._conv(y, block["expand"], same=True), skip))
            self._record(("res2c_relu", "res3b3_relu", "res4b22_relu", "res5c_relu")[stage - 2], x)
        return x

    def forward(self, image):
        """Return (planes, segmentation logits, non-planar depth) before CRF."""
        self._check_image(image)
        features = self._backbone(image)
        branches, global_pool = [], None
        for index, size in enumerate((1, 2, 4, 8)):
            kernel = (features.shape[1] // size, features.shape[2] // size)
            pooled = self._record(f"res5d_pool{index + 1}", mesh_avg_pool2d(features, kernel_size=kernel, stride=kernel))
            if index == 0:
                global_pool = pooled
            projected = mesh_relu(self._conv(pooled, self.pyramid[index]))
            branches.append(mesh_interpolate(projected, features.shape[1:3], mode="bilinear", coordinate_mode="asymmetric"))
        # The plane regressor uses the original 2048 channels, before projection.
        vector = self._reindex(global_pool, (image.shape[0], 2048))
        planes = self._reindex(self._linear(vector, self.plane_fc), (image.shape[0], self.num_planes, 3))
        combined = self._record("segmentation_concat", self._cat((features, *branches)))
        dense = self._record("segmentation_dropout", mesh_relu(self._conv(combined, self.fusion, same=True)))
        plane_logits = mesh_interpolate(self._conv(dense, self.plane_logits), self.image_size, mode="bilinear", coordinate_mode="asymmetric")
        mask = mesh_interpolate(self._conv(dense, self.non_plane_mask), self.image_size, mode="bilinear", coordinate_mode="asymmetric")
        depth = mesh_interpolate(self._conv(dense, self.non_plane_depth), self.image_size, mode="bilinear", coordinate_mode="asymmetric")
        return self._record("planes", planes), self._record("segmentation_logits", self._cat((plane_logits, mask))), self._record("non_planar_depth", depth)
