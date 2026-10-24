import torch
from torch import nn


def _convnextv2_dims(name):
    name = name.lower()
    if "tiny" in name:
        return (96, 192, 384, 768)
    if "small" in name:
        return (96, 192, 384, 768)
    if "base" in name:
        return (128, 256, 512, 1024)
    if "large" in name:
        return (192, 384, 768, 1536)
    raise ValueError(name)


class ConvNeXtV2Backbone(nn.Module):
    def __init__(self, name: str, in_chans: int = 3):
        super().__init__()
        import timm

        self.model = timm.create_model(
            name,
            pretrained=True,
            features_only=True,
            out_indices=(0, 1, 2, 3),
            in_chans=in_chans,   # 3ch / 4ch 대응
        )
        self.out_channels = _convnextv2_dims(name)

    def forward(self, x):
        if hasattr(x, "tensors"):
            x = x.tensors
        return self.model(x)


def build_backbone(args):
    if "convnext" in args.backbone:
        in_chans = 4 if getattr(args, "use_point_map", False) else 3
        return ConvNeXtV2Backbone(args.backbone, in_chans=in_chans)
    raise ValueError(args.backbone)
