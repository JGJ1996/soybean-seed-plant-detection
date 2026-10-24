# models/p2pnet.py
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from util.misc import NestedTensor
from .matcher import build_matcher_crowd
from .neck_fpn import SimpleFPN_3in
from .faster_rcnn_head import FasterRCNNHead, FasterRCNNConfig


# -------------------------
# Reference points (Crowd-only와 동일)
# -------------------------
def generate_reference_offsets(
    stride: int,
    row: int,
    line: int,
    device,
    dtype=torch.float32,
):
    """
    한 cell 내부에 row x line 개의 reference point를 배치.
    반환: [A, 2], A = row * line
    값은 cell center 기준 상대 오프셋(pixel unit).
    """
    row = int(row)
    line = int(line)

    if row <= 0 or line <= 0:
        raise ValueError(f"row and line must be positive, got row={row}, line={line}")

    step_x = float(stride) / float(line)
    step_y = float(stride) / float(row)

    shifts_x = (torch.arange(line, device=device, dtype=dtype) + 0.5) * step_x - float(stride) / 2.0
    shifts_y = (torch.arange(row, device=device, dtype=dtype) + 0.5) * step_y - float(stride) / 2.0

    yy, xx = torch.meshgrid(shifts_y, shifts_x, indexing="ij")
    offsets = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1)  # [A, 2]

    return offsets


def generate_reference_points_for_feature(
    feat_h: int,
    feat_w: int,
    stride: int,
    row: int,
    line: int,
    device,
    dtype=torch.float32,
):
    """
    feature map 전체 spatial 위치에 대해 row x line reference points 생성.
    반환: [1, Q, 2], Q = H * W * (row*line)
    """
    offsets = generate_reference_offsets(
        stride=stride,
        row=row,
        line=line,
        device=device,
        dtype=dtype,
    )  # [A, 2]

    ys = (torch.arange(feat_h, device=device, dtype=dtype) + 0.5) * float(stride)
    xs = (torch.arange(feat_w, device=device, dtype=dtype) + 0.5) * float(stride)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")

    centers = torch.stack([xx, yy], dim=-1).view(-1, 1, 2)   # [H*W, 1, 2]
    refs = offsets.view(1, -1, 2)                            # [1, A, 2]

    all_ref = centers + refs                                 # [H*W, A, 2]
    all_ref = all_ref.view(1, feat_h * feat_w * offsets.shape[0], 2)

    return all_ref


# -------------------------
# Point head
# -------------------------
class PointHead(nn.Module):
    def __init__(self, in_channels=256, num_classes=2, row: int = 3, line: int = 3):
        super().__init__()
        self.num_classes = int(num_classes)
        self.row = int(row)
        self.line = int(line)
        self.num_ref = self.row * self.line

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(inplace=True),
        )

        self.cls = nn.Conv2d(256, self.num_ref * self.num_classes, 1)
        self.reg = nn.Conv2d(256, self.num_ref * 2, 1)

    def forward(self, feat: torch.Tensor, stride: int):
        """
        Returns:
          - pred_logits: [B,Q,2]
          - pred_points: [B,Q,2]
          - prob_map   : [B,1,H,W]
        """
        x = self.conv(feat)

        logits = self.cls(x)   # [B, A*C, H, W]
        reg = self.reg(x)      # [B, A*2, H, W]

        B, _, H, W = reg.shape
        A = self.num_ref

        ref_points = generate_reference_points_for_feature(
            feat_h=H,
            feat_w=W,
            stride=stride,
            row=self.row,
            line=self.line,
            device=feat.device,
            dtype=feat.dtype,
        )  # [1, H*W*A, 2]

        logits_hw = logits.permute(0, 2, 3, 1).contiguous().view(B, H, W, A, self.num_classes)
        pred_logits = logits_hw.view(B, H * W * A, self.num_classes)

        reg_hw = reg.permute(0, 2, 3, 1).contiguous().view(B, H, W, A, 2)
        pred_offsets = reg_hw.view(B, H * W * A, 2) * float(stride)

        pred_points = ref_points.to(pred_offsets.device, pred_offsets.dtype).repeat(B, 1, 1) + pred_offsets

        # det guidance용 prob_map
        probs_obj = torch.softmax(logits_hw, dim=-1)[..., 0]   # [B,H,W,A]
        probs_obj = probs_obj.permute(0, 3, 1, 2).contiguous() # [B,A,H,W]
        prob_map = probs_obj.max(dim=1, keepdim=True).values   # [B,1,H,W]

        return {
            "pred_logits": pred_logits,
            "pred_points": pred_points,
            "prob_map": prob_map,
        }


# -------------------------
# Criterion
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

        for t in targets:
            if "labels" not in t or t["labels"] is None:
                n = t["point"].shape[0]
                t["labels"] = torch.zeros((n,), dtype=torch.int64, device=t["point"].device)

        for b, (src_idx, tgt_idx) in enumerate(indices):
            if len(src_idx) == 0:
                continue
            target_classes[b, src_idx] = targets[b]["labels"][tgt_idx].to(torch.int64)

        loss_ce = F.cross_entropy(
            src_logits.transpose(1, 2),
            target_classes,
            weight=self.empty_weight
        )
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
# Model
# -------------------------
class MultiTaskP2PNet(nn.Module):
    def __init__(
        self,
        backbone,
        fpn: SimpleFPN_3in,
        point_head: PointHead,
        det_head: Optional[FasterRCNNHead] = None,
        use_point_on: str = "P2",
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
        if not isinstance(feats, (list, tuple)) or len(feats) < 4:
            raise ValueError("Backbone must return list/tuple of 4 features: [C1,C2,C3,C4]")

        c2 = feats[1]  # stride 8
        c3 = feats[2]  # stride 16
        c4 = feats[3]  # stride 32

        # 1) top-down FPN
        fpn_feats = self.fpn(c2, c3, c4)  # {"P2","P3","P4"}

        # 2) point detection on selected level
        p_point = fpn_feats[self.use_point_on]
        stride_map = {
            "P2": 8,
            "P3": 16,
            "P4": 32,
        }
        stride = stride_map[self.use_point_on]
        out_point = self.point_head(p_point, stride=stride)

        prob_map = out_point.get("prob_map", None)

        # 3) box detection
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

            det_out, det_losses = self.det_head(
                images=images_list,
                features=fpn_feats,
                prob_map=prob_map,
                targets=targets_det,
            )

        if self.training:
            return out_point, det_out, det_losses
        else:
            return {"point": out_point, "det": det_out, "det_losses": det_losses}


def build(args, training=True):
    from .backbone import build_backbone

    backbone = build_backbone(args)
    fpn = SimpleFPN_3in(out_channels=256)

    point_head = PointHead(
        in_channels=256,
        num_classes=2,
        row=int(getattr(args, "row", 3)),
        line=int(getattr(args, "line", 3)),
    )

    det_head = None
    if training or getattr(args, "lambda_det", 1.0) > 0:
        det_head = FasterRCNNHead(cfg=FasterRCNNConfig())

    model = MultiTaskP2PNet(
        backbone=backbone,
        fpn=fpn,
        point_head=point_head,
        det_head=det_head,
        use_point_on=getattr(args, "use_point_on", "P2"),
    )

    matcher = build_matcher_crowd(args)
    criterion = SetCriterion_Crowd(
        matcher=matcher,
        eos_coef=getattr(args, "eos_coef", 0.5),
        point_loss_coef=getattr(args, "point_loss_coef", 0.0002),
        num_classes=2,
    )

    return model, criterion