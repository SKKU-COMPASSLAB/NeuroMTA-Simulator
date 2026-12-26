"""MiDaS v2.1 Small: EfficientNet-Lite3 and the small RefineNet decoder."""

from neuromta.system.software.api import *
from neuromta.system.software.nn.common import MeshNetworkBase

__all__ = ["MiDaSV21Small"]


class MiDaSV21Small(MeshNetworkBase):
    # Repeats, kernel, first stride, expansion, output channels.
    ENCODER_STAGES = ((1, 3, 1, 1, 24), (3, 3, 2, 6, 32), (3, 5, 2, 6, 48),
                      (5, 3, 2, 6, 96), (5, 5, 1, 6, 136), (6, 5, 2, 6, 232), (1, 3, 1, 6, 384))

    def __init__(self, image_size=(192, 256), features=64, expand=True, non_negative=True):
        super().__init__()
        if isinstance(features, bool) or not isinstance(features, int) or features < 2 or features % 2:
            raise ValueError("features must be a positive even integer.")
        if not isinstance(expand, bool) or not isinstance(non_negative, bool):
            raise TypeError("expand and non_negative must be booleans.")
        self._init_graph(image_size)
        self.features, self.expand, self.non_negative = features, expand, non_negative
        # Encoder Conv->BN pairs use precomputed folded weights/biases.
        self.stem = self._conv_parameters("encoder/stem", 3, 32)
        self.encoder_stages = []
        channels = 32
        for stage, (repeats, kernel, stride, expansion, output) in enumerate(self.ENCODER_STAGES):
            blocks = []
            for index in range(repeats):
                name = f"encoder/stage{stage}/{index}"
                hidden = channels * expansion
                blocks.append({"expand": self._conv_parameters(f"{name}/expand", channels, hidden, 1) if expansion != 1 else None,
                               "depthwise": self._conv_parameters(f"{name}/depthwise", hidden, hidden, kernel, groups=hidden),
                               "project": self._conv_parameters(f"{name}/project", hidden, output, 1),
                               "stride": stride if index == 0 else 1,
                               "residual": channels == output and (index > 0 or stride == 1)})
                channels = output
            self.encoder_stages.append(tuple(blocks))
        self.encoder_stages = tuple(self.encoder_stages)
        widths = tuple(features * (2 ** i if expand else 1) for i in range(4))
        self.scratch = tuple(self._conv_parameters(f"scratch/{i}", source, width, bias=False) for i, (source, width) in enumerate(zip((32, 48, 136, 384), widths)))
        self.fusion = []
        for level, width in enumerate(widths):
            name = f"fusion/{level}"
            unit = lambda suffix: (self._conv_parameters(f"{name}/{suffix}/conv1", width, width), self._conv_parameters(f"{name}/{suffix}/conv2", width, width))
            self.fusion.append({"skip": unit("skip") if level < 3 else None, "main": unit("main"),
                                "output": self._conv_parameters(f"{name}/output", width, width // 2 if expand and level > 0 else width, 1)})
        self.fusion = tuple(self.fusion)
        self.output_convs = (self._conv_parameters("output/0", features, features // 2), self._conv_parameters("output/2", features // 2, 32), self._conv_parameters("output/4", 32, 1, 1))

    @classmethod
    def _residual_unit(cls, x, parameters):
        y = cls._conv(mesh_relu(x), parameters[0])
        y = cls._conv(mesh_relu(y), parameters[1])
        return mesh_add(y, x)

    def _encoder(self, x):
        x = self._record("stem", mesh_relu6(self._conv(x, self.stem, stride=2, same=True)))
        features = []
        for stage, blocks in enumerate(self.encoder_stages):
            for block in blocks:
                residual = x
                if block["expand"] is not None:
                    x = mesh_relu6(self._conv(x, block["expand"]))
                x = mesh_relu6(self._conv(x, block["depthwise"], stride=block["stride"], same=True))
                x = self._conv(x, block["project"])
                if block["residual"]:
                    x = mesh_add(x, residual)
            self._record(f"encoder_stage{stage}", x)
            if stage in (1, 2, 4, 6):
                features.append(self._record(f"layer{len(features) + 1}", x))
        return tuple(features)

    def forward(self, image):
        """Return a NHWC nonnegative relative inverse-depth map by default."""
        self._check_image(image)
        encoded = self._encoder(image)
        projected = tuple(self._conv(x, p) for x, p in zip(encoded, self.scratch))
        x = projected[3]
        for level in range(3, -1, -1):
            block = self.fusion[level]
            if level < 3:
                x = mesh_add(x, self._residual_unit(projected[level], block["skip"]))
            x = self._residual_unit(x, block["main"])
            x = mesh_interpolate(x, (2 * x.shape[1], 2 * x.shape[2]), mode="bilinear", align_corners=True)
            x = self._record(f"path{level + 1}", self._conv(x, block["output"]))
        x = self._conv(x, self.output_convs[0])
        x = mesh_interpolate(x, self.image_size, mode="bilinear", align_corners=False)
        x = mesh_relu(self._conv(x, self.output_convs[1]))
        x = self._conv(x, self.output_convs[2])
        return self._record("inverse_depth", mesh_relu(x) if self.non_negative else x)
