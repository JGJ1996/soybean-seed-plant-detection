# models/p2pnet.py
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from util.misc import NestedTensor
from .matcher import build_matcher_crowd
from .neck_fpn import SimpleFPN_3in
from .faster_rcnn_head import FasterRCNNFPNHead, DetectionConfig


# -------------------------
# Point head (P2P-like)
# -------------------------
class PointHead(nn.Module):
    def __init__(self, in_channels=256, num_classes=2):
        super().__init__()
        self.num_classes = num_classes

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.cls = nn.Conv2d(256, num_classes, 1)  # obj(0), no-obj(1)
        self.reg = nn.Conv2d(256, 2, 1)            # (dx,dy) on grid center

    def forward(self, feat: torch.Tensor, stride: int):
        x = self.conv(feat)
        logits = self.cls(x)  # [B,2,H,W]
        reg = self.reg(x)     # [B,2,H,W]

        B, _, H, W = reg.shape
        ys = torch.arange(H, device=reg.device, dtype=torch.float32) + 0.5
        xs = torch.arange(W, device=reg.device, dtype=torch.float32) + 0.5
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        ap = torch.stack([xx, yy], dim=-1).view(1, H * W, 2) * float(stride)

        reg = reg.permute(0, 2, 3, 1).contiguous().view(B, H * W, 2) * float(stride)
        pred_points = ap.repeat(B, 1, 1) + reg
        pred_logits = logits.permute(0, 2, 3, 1).contiguous().view(B, H * W, 2)

        return {"pred_logits": pred_logits, "pred_points": pred_points}


# -------------------------
# Criterion (Crowd/P2P style)
# -------------------------
class SetCriterion_Crowd(nn.Module):
    def __init__(self, matcher, eos_coef=0.5, point_loss_coef=0.0002, num_classes=2):
        super().__init__()
        self.matcher = matcher
        self.eos_coef = eos_coef
        self.point_loss_coef = point_loss_coef
        self.num_classes = num_classes

        empty_weight = torch.ones(self.num_classes)
        empty_weight[-1] = self.eos_coef
        self.register_buffer("empty_weight", empty_weight)

    def loss_labels(self, outputs, targets, indices):
        src_logits = outputs["pred_logits"]  # [B,Q,2]
        B, Q, C = src_logits.shape

        target_classes = torch.full((B, Q), C - 1, dtype=torch.int64, device=src_logits.device)

        for i, t in enumerate(targets):
            if "labels" not in t or t["labels"] is None:
                n = t["point"].shape[0]
                t["labels"] = torch.zeros((n,), dtype=torch.int64, device=src_logits.device)

        for b, (src_idx, tgt_idx) in enumerate(indices):
            if len(src_idx) == 0:
                continue
            target_classes[b, src_idx] = targets[b]["labels"][tgt_idx].to(torch.int64)

        loss_ce = F.cross_entropy(src_logits.transpose(1, 2), target_classes, weight=self.empty_weight)
        return {"loss_point_cls": loss_ce}

    def loss_points(self, outputs, targets, indices):
        src_pts = outputs["pred_points"]
        loss = 0.0
        n_total = 0

        for b, (src_idx, tgt_idx) in enumerate(indices):
            if len(src_idx) == 0:
                continue
            tgt_pts = targets[b]["point"].to(src_pts.device)
            matched_src = src_pts[b, src_idx]
            matched_tgt = tgt_pts[tgt_idx]
            loss = loss + F.l1_loss(matched_src, matched_tgt, reduction="sum")
            n_total += matched_src.shape[0]

        if n_total == 0:
            return {"loss_point_reg": src_pts.sum() * 0.0}

        loss = loss / float(n_total)
        return {"loss_point_reg": loss}

    def forward(self, outputs, targets):
        fixed_targets = []
        for t in targets:
            if isinstance(t, (list, tuple)):
                fixed_targets.append(
                    t[0] if len(t) else {"point": torch.zeros((0, 2), device=outputs["pred_points"].device)}
                )
            else:
                fixed_targets.append(t)
        targets = fixed_targets

        indices = self.matcher(outputs, targets)
        losses = {}
        losses.update(self.loss_labels(outputs, targets, indices))
        losses.update(self.loss_points(outputs, targets, indices))
        losses["loss_point_reg"] = losses["loss_point_reg"] * self.point_loss_coef
        return losses


# -------------------------
# MultiTask Model
# -------------------------
class MultiTaskP2PNet(nn.Module):
    def __init__(
        self,
        backbone,
        fpn: SimpleFPN_3in,
        point_head: PointHead,
        det_head: Optional[FasterRCNNFPNHead] = None,
        use_point_on: str = "P3",
    ):
        super().__init__()
        self.backbone = backbone
        self.fpn = fpn
        self.point_head = point_head
        self.det_head = det_head
        self.use_point_on = use_point_on

    def forward(self, samples: NestedTensor, targets_point=None, targets_det=None):
        if isinstance(samples, torch.Tensor):
            samples = NestedTensor(samples, mask=None)

        x = samples.tensors  # [B,3,H,W]

        feats = self.backbone(x)
        if isinstance(feats, (list, tuple)) and len(feats) >= 3:
            c2, c3, c4 = feats[-3], feats[-2], feats[-1]
        else:
            raise ValueError("Backbone must return list/tuple of features length >= 3")

        fpn_feats = self.fpn(c2, c3, c4)

        P_point = fpn_feats[self.use_point_on]
        stride = 16 if self.use_point_on == "P3" else (8 if self.use_point_on == "P2" else 32)
        out_point = self.point_head(P_point, stride=stride)

        det_losses = {}
        det_out = None

        if self.det_head is not None:
            images_list = [img for img in x]

            if self.training and targets_det is None:
                targets_det = []
                for _ in range(x.shape[0]):
                    targets_det.append({
                        "boxes": torch.zeros((0, 4), device=x.device),
                        "labels": torch.zeros((0,), dtype=torch.int64, device=x.device),
                    })

            det_out, det_losses = self.det_head(images_list, fpn_feats, targets_det)

        if self.training:
            return out_point, det_losses
        else:
            return {"point": out_point, "det": det_out, "det_losses": det_losses}


# -------------------------
# build()
# -------------------------
def build(args, training=True):
    from .backbone import build_backbone

    backbone = build_backbone(args)
    fpn = SimpleFPN_3in(out_channels=256)
    point_head = PointHead(in_channels=256, num_classes=2)

    det_cfg = DetectionConfig()
    det_head = FasterRCNNFPNHead(cfg=det_cfg)

    model = MultiTaskP2PNet(
        backbone=backbone,
        fpn=fpn,
        point_head=point_head,
        det_head=det_head,
        use_point_on="P3",
    )

    matcher = build_matcher_crowd(args)
    criterion = SetCriterion_Crowd(
        matcher=matcher,
        eos_coef=getattr(args, "eos_coef", 0.5),
        point_loss_coef=getattr(args, "point_loss_coef", 0.0002),
        num_classes=2,
    )

    return model, criterion