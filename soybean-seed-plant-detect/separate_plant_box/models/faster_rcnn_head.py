from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from torchvision.ops import MultiScaleRoIAlign
from torchvision.models.detection.rpn import (
    AnchorGenerator,
    RPNHead,
    RegionProposalNetwork,
)
from torchvision.models.detection.roi_heads import RoIHeads
from torchvision.models.detection.image_list import ImageList


@dataclass
class FasterRCNNConfig:
    # anchors (P2,P3,P4)
    anchor_sizes: Tuple[int, int, int] = (64, 128, 256)
    anchor_ratios: Tuple[float, float, float, float, float] = (
        0.25, 0.33, 0.5, 1.0, 2.0
    )

    # RPN IoU
    rpn_fg_iou_thresh: float = 0.5
    rpn_bg_iou_thresh: float = 0.3

    # RPN proposals
    rpn_pre_nms_top_n_train: int = 2000
    rpn_post_nms_top_n_train: int = 1000
    rpn_pre_nms_top_n_test: int = 1000
    rpn_post_nms_top_n_test: int = 500
    rpn_nms_thresh: float = 0.7

    # ROI IoU
    roi_fg_iou_thresh: float = 0.5
    roi_bg_iou_thresh: float = 0.3
    box_fg_iou_thresh: float = 0.5

    # ROI output
    box_nms_thresh: float = 0.5
    detections_per_img: int = 300
    roi_score_thresh: float = 0.05

    # kept for backbone-side normalization config
    min_size: int = 1024
    max_size: int = 1024
    image_mean: Tuple[float, ...] = (0.0, 0.0, 0.0)
    image_std: Tuple[float, ...] = (1.0, 1.0, 1.0)


class FastRCNNPredictor(nn.Module):
    def __init__(self, representation_size: int, num_classes: int):
        super().__init__()
        self.cls_score = nn.Linear(representation_size, num_classes)
        self.bbox_pred = nn.Linear(representation_size, num_classes * 4)

    def forward(self, x):
        scores = self.cls_score(x)
        bbox_deltas = self.bbox_pred(x)
        return scores, bbox_deltas


class FasterRCNNHead(nn.Module):
    """
    Standard Faster R-CNN head on top of P2/P3/P4 features.

    Important:
    - images must already be an ImageList
    - images/tensors and targets must already be in the same resized coordinate space
    - normalization must be done BEFORE backbone
    """
    def __init__(self, cfg: FasterRCNNConfig = FasterRCNNConfig()):
        super().__init__()
        self.cfg = cfg

        sizes = tuple((s,) for s in self.cfg.anchor_sizes)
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

        num_classes = 2  # background + foreground
        self.box_predictor = FastRCNNPredictor(
            representation_size=representation_size,
            num_classes=num_classes,
        )

        self.roi_heads = RoIHeads(
            box_roi_pool=self.box_roi_pool,
            box_head=self.box_head,
            box_predictor=self.box_predictor,
            fg_iou_thresh=self.cfg.roi_fg_iou_thresh,
            bg_iou_thresh=self.cfg.roi_bg_iou_thresh,
            batch_size_per_image=512,
            positive_fraction=0.25,
            bbox_reg_weights=None,
            score_thresh=self.cfg.roi_score_thresh,
            nms_thresh=self.cfg.box_nms_thresh,
            detections_per_img=self.cfg.detections_per_img,
            mask_roi_pool=None,
            mask_head=None,
            mask_predictor=None,
            keypoint_roi_pool=None,
            keypoint_head=None,
            keypoint_predictor=None,
        )

    def forward(
        self,
        images: ImageList,
        features: Dict[str, torch.Tensor],
        targets: Optional[List[Dict]] = None,
    ):
        if self.training and targets is None:
            raise ValueError("targets should not be None in training mode")

        proposals, rpn_losses = self.rpn(images, features, targets)
        det_out, roi_losses = self.roi_heads(
            features,
            proposals,
            images.image_sizes,
            targets,
        )

        losses = {}
        losses.update(rpn_losses)
        losses.update(roi_losses)

        return det_out, losses