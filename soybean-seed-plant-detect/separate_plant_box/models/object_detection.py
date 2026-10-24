import torch
import torch.nn as nn

from torchvision.models.detection.image_list import ImageList

from .backbone import build_backbone
from .neck_fpn import SimpleFPN_3in
from .faster_rcnn_head import FasterRCNNHead, FasterRCNNConfig


def _tensor_to_image_list(x: torch.Tensor):
    return [x[i] for i in range(x.shape[0])]


def _infer_image_sizes_from_tensor_list(images_list):
    sizes = []
    for img in images_list:
        if not torch.is_tensor(img) or img.dim() != 3:
            raise TypeError(f"Each image must be a 3D tensor. Got {type(img)}")
        _, h, w = img.shape
        sizes.append((h, w))
    return sizes


def _infer_image_sizes_from_nested_tensor(samples):
    if not hasattr(samples, "mask") or samples.mask is None:
        x = samples.tensors
        b, _, h, w = x.shape
        return [(h, w)] * b

    sizes = []
    mask = samples.mask  # (B,H,W), padded region=True
    for i in range(mask.shape[0]):
        valid = ~mask[i]
        rows = torch.where(valid.any(dim=1))[0]
        cols = torch.where(valid.any(dim=0))[0]

        if len(rows) == 0 or len(cols) == 0:
            h = 0
            w = 0
        else:
            h = int(rows[-1].item() - rows[0].item() + 1)
            w = int(cols[-1].item() - cols[0].item() + 1)
        sizes.append((h, w))
    return sizes


class ObjectDetectionModel(nn.Module):
    def __init__(self, backbone, fpn, det_head, image_mean, image_std):
        super().__init__()
        self.backbone = backbone
        self.fpn = fpn
        self.det_head = det_head

        mean = torch.tensor(image_mean, dtype=torch.float32).view(-1, 1, 1)
        std = torch.tensor(image_std, dtype=torch.float32).view(-1, 1, 1)
        self.register_buffer("image_mean", mean, persistent=False)
        self.register_buffer("image_std", std, persistent=False)

    def _normalize_batch(self, x_batch: torch.Tensor) -> torch.Tensor:
        if x_batch.dim() != 4:
            raise ValueError(f"x_batch must be 4D (B,C,H,W), got shape={tuple(x_batch.shape)}")

        if x_batch.shape[1] != self.image_mean.shape[0]:
            raise ValueError(
                f"Channel mismatch: input has {x_batch.shape[1]} channels, "
                f"but mean/std expect {self.image_mean.shape[0]} channels"
            )

        return (x_batch - self.image_mean) / self.image_std

    def forward(self, samples, targets_det=None):
        if hasattr(samples, "tensors"):
            x = samples.tensors
            image_sizes = _infer_image_sizes_from_nested_tensor(samples)

            if isinstance(x, torch.Tensor):
                if x.dim() != 4:
                    raise ValueError(f"NestedTensor.tensors must be 4D, got {tuple(x.shape)}")
                x_batch = x
            else:
                raise TypeError(f"Unsupported NestedTensor tensor type: {type(x)}")

        else:
            x = samples

            if isinstance(x, (list, tuple)):
                images_list = list(x)
                image_sizes = _infer_image_sizes_from_tensor_list(images_list)
                x_batch = torch.stack(images_list, dim=0)

            elif torch.is_tensor(x):
                if x.dim() == 3:
                    image_sizes = [(int(x.shape[1]), int(x.shape[2]))]
                    x_batch = x.unsqueeze(0)
                elif x.dim() == 4:
                    image_sizes = _infer_image_sizes_from_tensor_list(_tensor_to_image_list(x))
                    x_batch = x
                else:
                    raise ValueError(f"Unsupported tensor dim: {x.dim()}")
            else:
                raise TypeError(f"Unsupported samples type: {type(samples)}")

        # backbone input must be normalized BEFORE feature extraction
        x_batch = self._normalize_batch(x_batch)

        feats = self.backbone(x_batch)  # [c1, c2, c3, c4]

        fpn_feats = self.fpn(
            feats[1],
            feats[2],
            feats[3],
        )  # dict: P2, P3, P4

        # RPN / ROIHeads expect ImageList
        images = ImageList(x_batch, image_sizes)

        det_out, det_losses = self.det_head(
            images,
            fpn_feats,
            targets_det,
        )

        if self.training:
            return det_losses
        return det_out


def build(args, training=True):
    use_point_map = bool(getattr(args, "use_point_map", False))

    if use_point_map:
        mean = (0.485, 0.456, 0.406, 0.0)
        std = (0.229, 0.224, 0.225, 1.0)
    else:
        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)

    cfg = FasterRCNNConfig(
        min_size=1024,
        max_size=1024,
        roi_score_thresh=0.0,
        detections_per_img=300,
        image_mean=mean,
        image_std=std,
    )

    backbone = build_backbone(args)
    fpn = SimpleFPN_3in(out_channels=256)
    det_head = FasterRCNNHead(cfg=cfg)

    model = ObjectDetectionModel(
        backbone=backbone,
        fpn=fpn,
        det_head=det_head,
        image_mean=mean,
        image_std=std,
    )

    if training:
        model.train()
    else:
        model.eval()

    return model