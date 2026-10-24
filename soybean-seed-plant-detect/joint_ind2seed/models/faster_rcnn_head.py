from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from torchvision.ops import MultiScaleRoIAlign
from torchvision.models.detection.rpn import AnchorGenerator, RPNHead, RegionProposalNetwork
from torchvision.models.detection.roi_heads import RoIHeads, fastrcnn_loss
from torchvision.models.detection.transform import GeneralizedRCNNTransform


@dataclass
class FasterRCNNConfig:
    anchor_sizes: Tuple[int, int, int] = (64, 128, 256)
    anchor_ratios: Tuple[float, ...] = (0.25, 0.33, 0.5, 1.0, 2.0)

    rpn_fg_iou_thresh: float = 0.7
    rpn_bg_iou_thresh: float = 0.3

    rpn_pre_nms_top_n_train: int = 2000
    rpn_post_nms_top_n_train: int = 1000
    rpn_pre_nms_top_n_test: int = 1000
    rpn_post_nms_top_n_test: int = 400
    rpn_nms_thresh: float = 0.8

    box_fg_iou_thresh: float = 0.5
    box_bg_iou_thresh: float = 0.5
    box_batch_size_per_image: int = 512
    box_positive_fraction: float = 0.25

    box_score_thresh: float = 0.05
    box_nms_thresh: float = 0.6
    detections_per_img: int = 50

    # shared ROIAlign output size
    roi_output_size: int = 11


class FasterRCNNHead(nn.Module):
    """
    Detection branch.
    - train:
        * box loss: sampled ROI 전체(positive + negative)로 계산
        * point branch용 ROI: sampled ROI 중 positive ROI만 반환
    - eval:
        * final detections를 생성
        * point branch용 ROI: final detections box만 반환
    """

    def __init__(self, cfg: FasterRCNNConfig = FasterRCNNConfig()):
        super().__init__()
        self.cfg = cfg

        # dataset에서 이미 Normalize를 수행하므로 neutral 설정
        self.transform = GeneralizedRCNNTransform(
            min_size=1024,
            max_size=1024,
            image_mean=[0.0, 0.0, 0.0],
            image_std=[1.0, 1.0, 1.0],
        )

        sizes = tuple((s,) for s in self.cfg.anchor_sizes)
        ratios = (self.cfg.anchor_ratios,) * 3

        self.anchor_generator = AnchorGenerator(
            sizes=sizes,
            aspect_ratios=ratios,
        )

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

        self.shared_roi_pool = MultiScaleRoIAlign(
            featmap_names=["P2", "P3", "P4"],
            output_size=self.cfg.roi_output_size,
            sampling_ratio=2,
        )

        representation_size = 1024
        roi_feat_hw = int(self.cfg.roi_output_size) * int(self.cfg.roi_output_size)

        self.box_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * roi_feat_hw, representation_size),
            nn.ReLU(inplace=True),
            nn.Linear(representation_size, representation_size),
            nn.ReLU(inplace=True),
        )

        num_classes = 2  # background + foreground(plant)

        class FastRCNNPredictor(nn.Module):
            def __init__(self, in_features: int, num_classes: int):
                super().__init__()
                self.cls_score = nn.Linear(in_features, num_classes)
                self.bbox_pred = nn.Linear(in_features, num_classes * 4)

            def forward(self, x):
                scores = self.cls_score(x)
                bbox_deltas = self.bbox_pred(x)
                return scores, bbox_deltas

        self.box_predictor = FastRCNNPredictor(representation_size, num_classes)

        self.roi_heads = RoIHeads(
            box_roi_pool=self.shared_roi_pool,
            box_head=self.box_head,
            box_predictor=self.box_predictor,
            fg_iou_thresh=self.cfg.box_fg_iou_thresh,
            bg_iou_thresh=self.cfg.box_bg_iou_thresh,
            batch_size_per_image=self.cfg.box_batch_size_per_image,
            positive_fraction=self.cfg.box_positive_fraction,
            bbox_reg_weights=None,
            score_thresh=self.cfg.box_score_thresh,
            nms_thresh=self.cfg.box_nms_thresh,
            detections_per_img=self.cfg.detections_per_img,
            mask_roi_pool=None,
            mask_head=None,
            mask_predictor=None,
            keypoint_roi_pool=None,
            keypoint_head=None,
            keypoint_predictor=None,
        )

    @staticmethod
    def _flatten_roi_info(
        proposals: List[torch.Tensor],
        matched_idxs: Optional[List[torch.Tensor]] = None,
        keep_masks: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns
        -------
        roi_boxes   : [R,4]
        roi_img_ids : [R]
        roi_gt_idxs : [R]  (eval에서는 -1)
        """
        device = proposals[0].device if len(proposals) > 0 else torch.device("cpu")
        all_boxes = []
        all_img_ids = []
        all_gt_idxs = []

        for img_id, boxes in enumerate(proposals):
            if boxes.numel() == 0:
                continue

            if keep_masks is not None:
                keep = keep_masks[img_id]
                boxes = boxes[keep]
                if matched_idxs is not None:
                    mids = matched_idxs[img_id][keep]
                else:
                    mids = torch.full((boxes.shape[0],), -1, dtype=torch.long, device=boxes.device)
            else:
                if matched_idxs is not None:
                    mids = matched_idxs[img_id]
                else:
                    mids = torch.full((boxes.shape[0],), -1, dtype=torch.long, device=boxes.device)

            if boxes.numel() == 0:
                continue

            all_boxes.append(boxes)
            all_img_ids.append(torch.full((boxes.shape[0],), img_id, dtype=torch.long, device=boxes.device))
            all_gt_idxs.append(mids)

        if len(all_boxes) == 0:
            return (
                torch.zeros((0, 4), dtype=torch.float32, device=device),
                torch.zeros((0,), dtype=torch.long, device=device),
                torch.zeros((0,), dtype=torch.long, device=device),
            )

        return torch.cat(all_boxes, dim=0), torch.cat(all_img_ids, dim=0), torch.cat(all_gt_idxs, dim=0)

    def forward(
        self,
        images: List[torch.Tensor],
        features: Dict[str, torch.Tensor],
        targets: Optional[List[Dict]] = None,
    ):
        if self.training and targets is None:
            raise ValueError("targets should not be None in training mode")

        images, targets = self.transform(images, targets)

        proposals, rpn_losses = self.rpn(images, features, targets)

        # -------------------------------------------------------
        # TRAIN
        # -------------------------------------------------------
        if self.training:
            proposals, matched_idxs, labels, regression_targets = self.roi_heads.select_training_samples(
                proposals, targets
            )

            total_sampled = sum(p.shape[0] for p in proposals)
            if total_sampled > 0:
                sampled_roi_feats = self.shared_roi_pool(features, proposals, images.image_sizes)
                box_features = self.roi_heads.box_head(sampled_roi_feats)
                class_logits, box_regression = self.roi_heads.box_predictor(box_features)

                loss_classifier, loss_box_reg = fastrcnn_loss(
                    class_logits, box_regression, labels, regression_targets
                )
            else:
                dev = next(iter(features.values())).device
                roi_sz = int(self.cfg.roi_output_size)
                sampled_roi_feats = torch.zeros((0, 256, roi_sz, roi_sz), dtype=torch.float32, device=dev)
                loss_classifier = torch.tensor(0.0, device=dev)
                loss_box_reg = torch.tensor(0.0, device=dev)

            losses = {}
            losses.update(rpn_losses)
            losses["loss_classifier"] = loss_classifier
            losses["loss_box_reg"] = loss_box_reg

            # point branch용: positive ROI만 사용
            pos_masks = [(lbl > 0) for lbl in labels]
            num_pos_total = int(sum(int(m.sum().item()) for m in pos_masks))

            if num_pos_total > 0:
                flat_pos_mask = torch.cat(pos_masks, dim=0)
                point_roi_feats = sampled_roi_feats[flat_pos_mask]

                roi_boxes, roi_img_ids, roi_gt_idxs = self._flatten_roi_info(
                    proposals=proposals,
                    matched_idxs=matched_idxs,
                    keep_masks=pos_masks,
                )
            else:
                dev = next(iter(features.values())).device
                roi_sz = int(self.cfg.roi_output_size)
                point_roi_feats = torch.zeros((0, 256, roi_sz, roi_sz), dtype=torch.float32, device=dev)
                roi_boxes = torch.zeros((0, 4), dtype=torch.float32, device=dev)
                roi_img_ids = torch.zeros((0,), dtype=torch.long, device=dev)
                roi_gt_idxs = torch.zeros((0,), dtype=torch.long, device=dev)

            point_roi_info = {
                "roi_feats": point_roi_feats,
                "roi_boxes": roi_boxes,
                "roi_img_ids": roi_img_ids,
                "roi_gt_indices": roi_gt_idxs,
            }

            return losses, point_roi_info

        # -------------------------------------------------------
        # EVAL
        # -------------------------------------------------------
        total_props = sum(p.shape[0] for p in proposals)
        dev = next(iter(features.values())).device

        if total_props > 0:
            roi_feats = self.shared_roi_pool(features, proposals, images.image_sizes)
            box_features = self.roi_heads.box_head(roi_feats)
            class_logits, box_regression = self.roi_heads.box_predictor(box_features)

            pred_boxes, pred_scores, pred_labels = self.roi_heads.postprocess_detections(
                class_logits, box_regression, proposals, images.image_sizes
            )

            detections = []
            for b, s, l in zip(pred_boxes, pred_scores, pred_labels):
                detections.append(
                    {
                        "boxes": b,
                        "scores": s,
                        "labels": l,
                    }
                )
        else:
            detections = []
            for _ in images.image_sizes:
                detections.append(
                    {
                        "boxes": torch.zeros((0, 4), dtype=torch.float32, device=dev),
                        "scores": torch.zeros((0,), dtype=torch.float32, device=dev),
                        "labels": torch.zeros((0,), dtype=torch.long, device=dev),
                    }
                )

        # point branch용: final positive detection box만 사용
        point_proposals = []
        for det in detections:
            keep = det["labels"] > 0
            point_proposals.append(det["boxes"][keep])

        num_point_rois = sum(p.shape[0] for p in point_proposals)
        if num_point_rois > 0:
            point_roi_feats = self.shared_roi_pool(features, point_proposals, images.image_sizes)
            roi_boxes, roi_img_ids, roi_gt_idxs = self._flatten_roi_info(
                proposals=point_proposals,
                matched_idxs=None,
                keep_masks=None,
            )
            roi_gt_idxs.fill_(-1)
        else:
            roi_sz = int(self.cfg.roi_output_size)
            point_roi_feats = torch.zeros((0, 256, roi_sz, roi_sz), dtype=torch.float32, device=dev)
            roi_boxes = torch.zeros((0, 4), dtype=torch.float32, device=dev)
            roi_img_ids = torch.zeros((0,), dtype=torch.long, device=dev)
            roi_gt_idxs = torch.zeros((0,), dtype=torch.long, device=dev)

        point_roi_info = {
            "roi_feats": point_roi_feats,
            "roi_boxes": roi_boxes,
            "roi_img_ids": roi_img_ids,
            "roi_gt_indices": roi_gt_idxs,
        }

        return detections, {}, point_roi_info