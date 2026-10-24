# models/faster_rcnn_head.py
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.ops import MultiScaleRoIAlign
from torchvision.models.detection.rpn import AnchorGenerator, RPNHead, RegionProposalNetwork
from torchvision.models.detection.roi_heads import RoIHeads
from torchvision.models.detection.transform import GeneralizedRCNNTransform


@dataclass
class FasterRCNNConfig:
    # Anchor: P2, P3, P4
    anchor_sizes: Tuple[int, int, int] = (64, 128, 256)
    anchor_ratios: Tuple[float, float, float, float, float] = (0.25, 0.33, 0.5, 1.0, 2.0)

    # RPN IoU
    rpn_fg_iou_thresh: float = 0.7
    rpn_bg_iou_thresh: float = 0.3

    # RPN proposals / NMS
    rpn_pre_nms_top_n_train: int = 512
    rpn_post_nms_top_n_train: int = 128
    rpn_pre_nms_top_n_test: int = 512
    rpn_post_nms_top_n_test: int = 128
    rpn_nms_thresh: float = 0.6

    # ROI
    box_fg_iou_thresh: float = 0.5
    box_bg_iou_thresh: float = 0.5
    box_nms_thresh: float = 0.6
    detections_per_img: int = 50


class FasterRCNNHead(nn.Module):
    """
    P2, P3, P4 + prob_map fusion
    -> RPN
    -> single-stage RoIHeads (Faster R-CNN)

    train:
        returns det_out, det_losses
    eval:
        returns det_out, det_losses({})
    """
    def __init__(self, cfg: FasterRCNNConfig = FasterRCNNConfig()):
        super().__init__()
        self.cfg = cfg

        self.transform = GeneralizedRCNNTransform(
            min_size=1024,
            max_size=1024,
            image_mean=[0.0, 0.0, 0.0],
            image_std=[1.0, 1.0, 1.0],
        )

        # prob_map fusion
        self.fuse_keys = ("P2", "P3", "P4")
        self.fuse_proj = nn.ModuleDict({
            k: nn.LazyConv2d(256, kernel_size=1) for k in self.fuse_keys
        })
        self.fuse_bn = nn.ModuleDict({
            k: nn.BatchNorm2d(256) for k in self.fuse_keys
        })
        self.fuse_act = nn.ReLU(inplace=True)

        # RPN
        sizes = tuple((s,) for s in self.cfg.anchor_sizes)   # ((64,), (128,), (256,))
        ratios = (self.cfg.anchor_ratios,) * 3
        self.anchor_generator = AnchorGenerator(sizes=sizes, aspect_ratios=ratios)

        num_anchors = self.anchor_generator.num_anchors_per_location()[0]
        self.rpn_head = RPNHead(in_channels=256, num_anchors=num_anchors)

        self.rpn = RegionProposalNetwork(
            self.anchor_generator,
            self.rpn_head,
            fg_iou_thresh=self.cfg.rpn_fg_iou_thresh,
            bg_iou_thresh=self.cfg.rpn_bg_iou_thresh,
            batch_size_per_image=256,
            positive_fraction=0.5,
            pre_nms_top_n={
                "training": self.cfg.rpn_pre_nms_top_n_train,
                "testing": self.cfg.rpn_pre_nms_top_n_test,
            },
            post_nms_top_n={
                "training": self.cfg.rpn_post_nms_top_n_train,
                "testing": self.cfg.rpn_post_nms_top_n_test,
            },
            nms_thresh=self.cfg.rpn_nms_thresh,
            score_thresh=0.0,
        )

        # ROI
        self.box_roi_pool = MultiScaleRoIAlign(
            featmap_names=["P2", "P3", "P4"],
            output_size=7,
            sampling_ratio=2,
        )

        representation_size = 1024
        self.box_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 7 * 7, representation_size),
            nn.ReLU(inplace=True),
            nn.Linear(representation_size, representation_size),
            nn.ReLU(inplace=True),
        )

        num_classes = 2  # bg + fg
        self.cls_score = nn.Linear(representation_size, num_classes)
        self.bbox_pred = nn.Linear(representation_size, num_classes * 4)

        class FastRCNNPredictor(nn.Module):
            def __init__(self, cls_score: nn.Linear, bbox_pred: nn.Linear):
                super().__init__()
                self.cls_score = cls_score
                self.bbox_pred = bbox_pred

            def forward(self, x):
                scores = self.cls_score(x)
                bbox_deltas = self.bbox_pred(x)
                return scores, bbox_deltas

        self.box_predictor = FastRCNNPredictor(self.cls_score, self.bbox_pred)

        self.roi_heads = RoIHeads(
            box_roi_pool=self.box_roi_pool,
            box_head=self.box_head,
            box_predictor=self.box_predictor,
            fg_iou_thresh=self.cfg.box_fg_iou_thresh,
            bg_iou_thresh=self.cfg.box_bg_iou_thresh,
            batch_size_per_image=512,
            positive_fraction=0.25,
            bbox_reg_weights=None,
            score_thresh=0.05,
            nms_thresh=self.cfg.box_nms_thresh,
            detections_per_img=self.cfg.detections_per_img,
            mask_roi_pool=None,
            mask_head=None,
            mask_predictor=None,
            keypoint_roi_pool=None,
            keypoint_head=None,
            keypoint_predictor=None,
        )

    def _fuse_prob_map(
        self,
        features: Dict[str, torch.Tensor],
        prob_map: Optional[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        if prob_map is None:
            return features

        out = {}
        for k in self.fuse_keys:
            feat = features[k]  # [B,256,H,W]
            pm = F.interpolate(prob_map, size=feat.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat([feat, pm], dim=1)  # [B,257,H,W]
            x = self.fuse_proj[k](x)
            x = self.fuse_bn[k](x)
            x = self.fuse_act(x)
            out[k] = x
        return out

    def _infer_detections(
        self,
        features: Dict[str, torch.Tensor],
        proposals: List[torch.Tensor],
        image_sizes: List[Tuple[int, int]],
    ) -> List[Dict[str, torch.Tensor]]:
        was_train = self.roi_heads.training
        self.roi_heads.train(False)
        try:
            with torch.no_grad():
                det_out, _ = self.roi_heads(features, proposals, image_sizes, targets=None)
        finally:
            self.roi_heads.train(was_train)
        return det_out

    def forward(
        self,
        images: List[torch.Tensor],
        features: Dict[str, torch.Tensor],
        prob_map: Optional[torch.Tensor] = None,
        targets: Optional[List[Dict]] = None,
    ):
        if self.training and targets is None:
            raise ValueError("targets should not be None in training mode")

        images, targets = self.transform(images, targets)
        features = self._fuse_prob_map(features, prob_map)

        proposals, rpn_losses = self.rpn(images, features, targets)

        if self.training:
            _, roi_losses = self.roi_heads(features, proposals, images.image_sizes, targets)
            det_out = self._infer_detections(features, proposals, images.image_sizes)

            losses = {}
            losses.update(rpn_losses)
            losses.update(roi_losses)
            return det_out, losses

        det_out, roi_losses = self.roi_heads(features, proposals, images.image_sizes, targets)
        losses = {}
        losses.update(rpn_losses)
        losses.update(roi_losses)
        return det_out, losses