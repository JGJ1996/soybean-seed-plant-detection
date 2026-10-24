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
    def __init__(self, name):
        super().__init__()
        import timm

        self.model = timm.create_model(
            name,
            pretrained=True,
            features_only=True,
            out_indices=(0, 1, 2, 3)
        )

        self.out_channels = _convnextv2_dims(name)

    def forward(self, x):
        # NestedTensor 대응
        if hasattr(x, "tensors"):
            x = x.tensors

        feats = self.model(x)  # list of 4
        return feats   # [C1, C2, C3, C4]


def build_backbone(args):
    if "convnext" in args.backbone:
        return ConvNeXtV2Backbone(args.backbone)
    raise ValueError(args.backbone)
