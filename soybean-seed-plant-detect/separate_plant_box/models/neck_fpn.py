# models/neck_fpn.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleFPN_3in(nn.Module):
    """
    input: (c2, c3, c4) = (H/8, H/16, H/32)
    output: dict {"P2","P3","P4"} all 256ch
    - LazyConv2d로 in_channels 자동 추론 -> backbone 채널 달라도 안터짐
    """
    def __init__(self, out_channels=256):
        super().__init__()
        self.out_channels = out_channels

        self.lateral2 = nn.LazyConv2d(out_channels, kernel_size=1)
        self.lateral3 = nn.LazyConv2d(out_channels, kernel_size=1)
        self.lateral4 = nn.LazyConv2d(out_channels, kernel_size=1)

        self.smooth2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.smooth3 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.smooth4 = nn.Conv2d(out_channels, out_channels, 3, padding=1)

    def forward(self, c2, c3, c4):
        p4 = self.lateral4(c4)                 # H/32
        p3 = self.lateral3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="nearest")  # H/16
        p2 = self.lateral2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="nearest")  # H/8

        p2 = self.smooth2(p2)
        p3 = self.smooth3(p3)
        p4 = self.smooth4(p4)

        return {"P2": p2, "P3": p3, "P4": p4}
