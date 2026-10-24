from typing import Optional, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from util.misc import NestedTensor
from .neck_fpn import SimpleFPN_3in
from .faster_rcnn_head import FasterRCNNHead, FasterRCNNConfig


class PointHeadSharedROI(nn.Module):
    """
    Positive ROI에 대해서만 point detection 수행.
    각 ROI 내부에서 dense reference point를 만들고 point cls/reg를 수행한다.
    """

    def __init__(self, in_channels=256, num_classes=2, row=3, line=3):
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

    def _generate_multi_reference_points_in_roi(
        self,
        roi_boxes: torch.Tensor,   # [R,4]
        H: int,
        W: int,
        device,
    ):
        """
        각 ROI 박스 내부에서 HxW cell grid를 만들고,
        각 cell 내부에 row x line reference point 생성.

        Returns:
            ref_points: [R, H*W*K, 2]
            cell_sizes: [R, 1, 2]   (cell_w, cell_h)
        """
        R = roi_boxes.shape[0]
        if R == 0:
            return (
                torch.zeros((0, H * W * self.num_ref, 2), dtype=torch.float32, device=device),
                torch.zeros((0, 1, 2), dtype=torch.float32, device=device),
            )

        x1 = roi_boxes[:, 0]
        y1 = roi_boxes[:, 1]
        x2 = roi_boxes[:, 2]
        y2 = roi_boxes[:, 3]

        roi_w = (x2 - x1).clamp(min=1.0)
        roi_h = (y2 - y1).clamp(min=1.0)

        cell_w = roi_w / float(W)
        cell_h = roi_h / float(H)

        ys = torch.arange(H, dtype=torch.float32, device=device)
        xs = torch.arange(W, dtype=torch.float32, device=device)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")  # [H,W]

        cx = x1[:, None, None] + (xx[None] + 0.5) * cell_w[:, None, None]
        cy = y1[:, None, None] + (yy[None] + 0.5) * cell_h[:, None, None]
        cell_centers = torch.stack([cx, cy], dim=-1)  # [R,H,W,2]

        dx = (
            (torch.arange(self.line, device=device, dtype=torch.float32) + 0.5) / float(self.line) - 0.5
        )
        dy = (
            (torch.arange(self.row, device=device, dtype=torch.float32) + 0.5) / float(self.row) - 0.5
        )

        dyy, dxx = torch.meshgrid(dy, dx, indexing="ij")
        local_offsets = torch.stack([dxx, dyy], dim=-1).view(1, 1, 1, self.num_ref, 2)

        scale = torch.stack([cell_w, cell_h], dim=-1).view(R, 1, 1, 1, 2)
        local_offsets = local_offsets * scale

        ref_points = cell_centers.unsqueeze(3) + local_offsets
        ref_points = ref_points.view(R, H * W * self.num_ref, 2)

        cell_sizes = torch.stack([cell_w, cell_h], dim=-1).view(R, 1, 2)
        return ref_points, cell_sizes

    def _build_flat_outputs_per_image(
        self,
        roi_pred_logits: List[torch.Tensor],
        roi_pred_points: List[torch.Tensor],
        roi_img_ids: torch.Tensor,
        num_images: int,
        device,
    ):
        C = self.num_classes
        per_img_logits = []
        per_img_points = []
        max_q = 0

        for img_id in range(num_images):
            idx = torch.where(roi_img_ids == img_id)[0]
            if idx.numel() == 0:
                logits_i = torch.zeros((0, C), dtype=torch.float32, device=device)
                points_i = torch.zeros((0, 2), dtype=torch.float32, device=device)
            else:
                logits_i = torch.cat([roi_pred_logits[j] for j in idx.tolist()], dim=0)
                points_i = torch.cat([roi_pred_points[j] for j in idx.tolist()], dim=0)

            per_img_logits.append(logits_i)
            per_img_points.append(points_i)
            max_q = max(max_q, logits_i.shape[0])

        if max_q == 0:
            return (
                torch.zeros((num_images, 0, C), dtype=torch.float32, device=device),
                torch.zeros((num_images, 0, 2), dtype=torch.float32, device=device),
            )

        pred_logits = torch.zeros((num_images, max_q, C), dtype=torch.float32, device=device)
        pred_points = torch.zeros((num_images, max_q, 2), dtype=torch.float32, device=device)

        # padded 영역은 no-object logit 크게
        pred_logits[..., 1] = 10.0

        for i in range(num_images):
            q = per_img_logits[i].shape[0]
            if q == 0:
                continue
            pred_logits[i, :q] = per_img_logits[i]
            pred_points[i, :q] = per_img_points[i]

        return pred_logits, pred_points

    def forward(
        self,
        roi_feats: torch.Tensor,        # [R,256,H,W]
        roi_boxes: torch.Tensor,        # [R,4]
        roi_img_ids: torch.Tensor,      # [R]
        roi_gt_indices: torch.Tensor,   # [R]
        num_images: int,
    ):
        device = roi_feats.device
        R = roi_feats.shape[0]

        if R == 0:
            pred_logits = torch.zeros((num_images, 0, self.num_classes), dtype=torch.float32, device=device)
            pred_points = torch.zeros((num_images, 0, 2), dtype=torch.float32, device=device)
            return {
                "pred_logits": pred_logits,
                "pred_points": pred_points,
                "roi_pred_logits": [],
                "roi_pred_points": [],
                "roi_boxes": roi_boxes,
                "roi_img_ids": roi_img_ids,
                "roi_gt_indices": roi_gt_indices,
            }

        x = self.conv(roi_feats)
        cls_logits = self.cls(x)
        reg = self.reg(x)

        _, _, H, W = reg.shape
        K = self.num_ref
        C = self.num_classes

        ref_points, cell_sizes = self._generate_multi_reference_points_in_roi(
            roi_boxes=roi_boxes,
            H=H,
            W=W,
            device=device,
        )

        reg = reg.view(R, K, 2, H, W)
        reg = reg.permute(0, 3, 4, 1, 2).contiguous().view(R, H * W * K, 2)
        reg = reg * cell_sizes

        cls_logits = cls_logits.view(R, K, C, H, W)
        cls_logits = cls_logits.permute(0, 3, 4, 1, 2).contiguous().view(R, H * W * K, C)

        pred_points_roi = ref_points + reg

        roi_pred_logits = [cls_logits[i] for i in range(R)]
        roi_pred_points = [pred_points_roi[i] for i in range(R)]

        pred_logits, pred_points = self._build_flat_outputs_per_image(
            roi_pred_logits=roi_pred_logits,
            roi_pred_points=roi_pred_points,
            roi_img_ids=roi_img_ids,
            num_images=num_images,
            device=device,
        )

        return {
            "pred_logits": pred_logits,
            "pred_points": pred_points,
            "roi_pred_logits": roi_pred_logits,
            "roi_pred_points": roi_pred_points,
            "roi_boxes": roi_boxes,
            "roi_img_ids": roi_img_ids,
            "roi_gt_indices": roi_gt_indices,
        }


class SetCriterion_Crowd_ROI(nn.Module):
    """
    Positive ROI에 대해서만 point loss 계산.
    각 ROI는 matched GT box 하나와 연결되어 있으며,
    해당 GT box 내부의 GT point들만 ROI의 target point로 사용한다.
    """

    def __init__(self, eos_coef=0.5, point_loss_coef=0.0002, num_classes=2):
        super().__init__()
        self.eos_coef = float(eos_coef)
        self.point_loss_coef = float(point_loss_coef)
        self.num_classes = int(num_classes)

        empty_weight = torch.ones(self.num_classes)
        empty_weight[-1] = self.eos_coef
        self.register_buffer("empty_weight", empty_weight)

    @staticmethod
    def _points_in_box(points: torch.Tensor, box: torch.Tensor):
        if points.numel() == 0:
            return points
        x1, y1, x2, y2 = box
        keep = (
            (points[:, 0] >= x1) &
            (points[:, 0] <= x2) &
            (points[:, 1] >= y1) &
            (points[:, 1] <= y2)
        )
        return points[keep]

    def forward(self, outputs, targets):
        device = outputs["pred_logits"].device

        roi_pred_logits = outputs.get("roi_pred_logits", [])
        roi_pred_points = outputs.get("roi_pred_points", [])
        roi_boxes = outputs.get("roi_boxes", torch.zeros((0, 4), device=device))
        roi_img_ids = outputs.get("roi_img_ids", torch.zeros((0,), dtype=torch.long, device=device))
        roi_gt_indices = outputs.get("roi_gt_indices", torch.zeros((0,), dtype=torch.long, device=device))

        if len(roi_pred_logits) == 0:
            zero = torch.tensor(0.0, device=device)
            return {
                "loss_point_cls": zero,
                "loss_point_reg": zero,
            }

        cls_losses = []
        reg_sum = torch.tensor(0.0, device=device)
        reg_count = 0

        for r in range(len(roi_pred_logits)):
            img_id = int(roi_img_ids[r].item())
            gt_idx = int(roi_gt_indices[r].item())

            if gt_idx < 0:
                continue

            pred_logits_r = roi_pred_logits[r]
            pred_points_r = roi_pred_points[r]
            roi_box_r = roi_boxes[r]

            gt_points_all = targets[img_id]["point"].to(device)
            gt_points_roi = self._points_in_box(gt_points_all, roi_box_r)

            Q, C = pred_logits_r.shape
            target_classes = torch.full((Q,), C - 1, dtype=torch.long, device=device)

            if gt_points_roi.numel() == 0:
                cls_loss = F.cross_entropy(
                    pred_logits_r,
                    target_classes,
                    weight=self.empty_weight,
                )
                cls_losses.append(cls_loss)
                continue

            out_prob = pred_logits_r.softmax(-1)
            cost_class = -out_prob[:, 0:1].repeat(1, gt_points_roi.shape[0])
            cost_point = torch.cdist(pred_points_r, gt_points_roi, p=2)
            cost = cost_class + 0.05 * cost_point

            row_ind, col_ind = linear_sum_assignment(cost.detach().cpu().numpy())
            row_ind = torch.as_tensor(row_ind, dtype=torch.long, device=device)
            col_ind = torch.as_tensor(col_ind, dtype=torch.long, device=device)

            target_classes[row_ind] = 0

            cls_loss = F.cross_entropy(
                pred_logits_r,
                target_classes,
                weight=self.empty_weight,
            )
            cls_losses.append(cls_loss)

            matched_pred = pred_points_r[row_ind]
            matched_tgt = gt_points_roi[col_ind]
            reg_sum = reg_sum + F.l1_loss(matched_pred, matched_tgt, reduction="sum")
            reg_count += matched_pred.shape[0]

        if len(cls_losses) == 0:
            loss_point_cls = torch.tensor(0.0, device=device)
        else:
            loss_point_cls = torch.stack(cls_losses).mean()

        if reg_count == 0:
            loss_point_reg = torch.tensor(0.0, device=device)
        else:
            loss_point_reg = (reg_sum / float(reg_count)) * self.point_loss_coef

        return {
            "loss_point_cls": loss_point_cls,
            "loss_point_reg": loss_point_reg,
        }


class MultiTaskP2PNet(nn.Module):
    def __init__(
        self,
        backbone,
        fpn: SimpleFPN_3in,
        point_head: PointHeadSharedROI,
        det_head: Optional[FasterRCNNHead] = None,
    ):
        super().__init__()
        self.backbone = backbone
        self.fpn = fpn
        self.point_head = point_head
        self.det_head = det_head

    def forward(self, samples: NestedTensor, targets_point=None, targets_det=None):
        if isinstance(samples, torch.Tensor):
            samples = NestedTensor(samples, mask=None)

        x = samples.tensors

        feats = self.backbone(x)
        if isinstance(feats, (list, tuple)) and len(feats) >= 3:
            c2, c3, c4 = feats[-3], feats[-2], feats[-1]
        else:
            raise ValueError("Backbone must return list/tuple of features length>=3")

        fpn_feats = self.fpn(c2, c3, c4)

        images_list = [img for img in x]

        if self.training and targets_det is None:
            targets_det = []
            for _ in range(x.shape[0]):
                targets_det.append(
                    {
                        "boxes": torch.zeros((0, 4), device=x.device),
                        "labels": torch.zeros((0,), dtype=torch.int64, device=x.device),
                    }
                )

        if self.training:
            det_losses, point_roi_info = self.det_head(images_list, fpn_feats, targets_det)

            out_point = self.point_head(
                roi_feats=point_roi_info["roi_feats"],
                roi_boxes=point_roi_info["roi_boxes"],
                roi_img_ids=point_roi_info["roi_img_ids"],
                roi_gt_indices=point_roi_info["roi_gt_indices"],
                num_images=x.shape[0],
            )
            return out_point, det_losses

        det_out, det_losses, point_roi_info = self.det_head(images_list, fpn_feats, targets_det)

        out_point = self.point_head(
            roi_feats=point_roi_info["roi_feats"],
            roi_boxes=point_roi_info["roi_boxes"],
            roi_img_ids=point_roi_info["roi_img_ids"],
            roi_gt_indices=point_roi_info["roi_gt_indices"],
            num_images=x.shape[0],
        )

        return {"point": out_point, "det": det_out, "det_losses": det_losses}


def build(args, training=True):
    from .backbone import build_backbone

    backbone = build_backbone(args)
    fpn = SimpleFPN_3in(out_channels=256)

    point_head = PointHeadSharedROI(
        in_channels=256,
        num_classes=2,
        row=getattr(args, "row", 3),
        line=getattr(args, "line", 3),
    )

    cfg = FasterRCNNConfig(
        roi_output_size=int(getattr(args, "point_roi_size", 11))
    )
    det_head = FasterRCNNHead(cfg=cfg)

    model = MultiTaskP2PNet(
        backbone=backbone,
        fpn=fpn,
        point_head=point_head,
        det_head=det_head,
    )

    criterion = SetCriterion_Crowd_ROI(
        eos_coef=getattr(args, "eos_coef", 0.5),
        point_loss_coef=getattr(args, "point_loss_coef", 0.0002),
        num_classes=2,
    )

    return model, criterion