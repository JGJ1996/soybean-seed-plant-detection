# models/neck_fpn.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleFPN_3in(nn.Module):
    """
    input :
        c2, c3, c4 = backbone features of stride 8, 16, 32
    output:
        {"P2","P3","P4"} all 256ch

    ConvNeXtV2 backbone feature mapping:
        C2 = feats[1]  (stride 8)
        C3 = feats[2]  (stride 16)
        C4 = feats[3]  (stride 32)

    Top-down FPN:
        P4 = lateral(C4)
        P3 = lateral(C3) + upsample(P4)
        P2 = lateral(C2) + upsample(P3)
    """

    def __init__(self, out_channels=256):
        super().__init__()
        self.out_channels = out_channels

        self.lateral2 = nn.LazyConv2d(out_channels, kernel_size=1)
        self.lateral3 = nn.LazyConv2d(out_channels, kernel_size=1)
        self.lateral4 = nn.LazyConv2d(out_channels, kernel_size=1)

        self.smooth2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.smooth3 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.smooth4 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, c2, c3, c4):
        # top-down
        p4 = self.lateral4(c4)  # stride 32

        p3 = self.lateral3(c3) + F.interpolate(
            p4, size=c3.shape[-2:], mode="nearest"
        )  # stride 16

        p2 = self.lateral2(c2) + F.interpolate(
            p3, size=c2.shape[-2:], mode="nearest"
        )  # stride 8

        # smoothing
        p2 = self.smooth2(p2)
        p3 = self.smooth3(p3)
        p4 = self.smooth4(p4)

        return {
            "P2": p2,  # stride 8
            "P3": p3,  # stride 16
            "P4": p4,  # stride 32
        }