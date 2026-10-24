import os
import glob
import random
import zlib
from typing import Tuple, Optional

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import cv2


def _stable_image_id_from_name(name: str) -> int:
    return int(zlib.adler32(name.encode("utf-8")) & 0xffffffff)


def _read_points_txt(path: str) -> np.ndarray:
    pts = []
    if not os.path.exists(path):
        return np.zeros((0, 2), dtype=np.float32)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            sp = line.split()
            if len(sp) < 2:
                continue
            pts.append([float(sp[0]), float(sp[1])])
    return np.asarray(pts, dtype=np.float32)


def _read_boxes_txt(path: str) -> np.ndarray:
    boxes = []
    if not os.path.exists(path):
        return np.zeros((0, 4), dtype=np.float32)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            sp = line.split()
            if len(sp) < 4:
                continue
            x1, y1, x2, y2 = map(float, sp[:4])
            xmin, xmax = (x1, x2) if x1 <= x2 else (x2, x1)
            ymin, ymax = (y1, y2) if y1 <= y2 else (y2, y1)
            boxes.append([xmin, ymin, xmax, ymax])
    return np.asarray(boxes, dtype=np.float32)


def _clip_boxes_xyxy(boxes: np.ndarray, w: int, h: int) -> np.ndarray:
    if boxes.size == 0:
        return boxes
    boxes = boxes.copy()
    boxes[:, 0] = np.clip(boxes[:, 0], 0, w - 1)
    boxes[:, 2] = np.clip(boxes[:, 2], 0, w - 1)
    boxes[:, 1] = np.clip(boxes[:, 1], 0, h - 1)
    boxes[:, 3] = np.clip(boxes[:, 3], 0, h - 1)
    keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    return boxes[keep]


def _resize_with_labels(
    img: np.ndarray,
    points: np.ndarray,
    boxes: np.ndarray,
    new_w: int,
    new_h: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    old_h, old_w = img.shape[:2]
    if old_w == new_w and old_h == new_h:
        return img, points, boxes

    sx = float(new_w) / float(old_w)
    sy = float(new_h) / float(old_h)

    img2 = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    if points.size > 0:
        points = points.copy()
        points[:, 0] *= sx
        points[:, 1] *= sy

    if boxes.size > 0:
        boxes = boxes.copy()
        boxes[:, 0] *= sx
        boxes[:, 2] *= sx
        boxes[:, 1] *= sy
        boxes[:, 3] *= sy

    boxes = _clip_boxes_xyxy(boxes, new_w, new_h)
    return img2, points, boxes


def _random_horizontal_flip(img: np.ndarray, points: np.ndarray, boxes: np.ndarray):
    H, W, _ = img.shape
    img = img[:, ::-1, :].copy()

    if points.size > 0:
        points = points.copy()
        points[:, 0] = (W - 1) - points[:, 0]

    if boxes.size > 0:
        boxes = boxes.copy()
        x1 = boxes[:, 0].copy()
        x2 = boxes[:, 2].copy()
        boxes[:, 0] = (W - 1) - x2
        boxes[:, 2] = (W - 1) - x1
        boxes = _clip_boxes_xyxy(boxes, W, H)

    return img, points, boxes


class SHHA(Dataset):
    IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")

    def __init__(
        self,
        data_root: str,
        transform=None,
        train: bool = False,
        resize_to: Optional[int] = 1024,
        patch: bool = False,
        flip: bool = False,
        num_patches: int = 4,
        patch_size: Optional[int] = 512
    ):
        self.data_root = data_root
        self.train = train
        self.transform = transform
        self.resize_to = resize_to
        self.patch = patch
        self.flip = flip
        self.num_patches = int(num_patches)
        self.patch_size = patch_size

        split = "train" if train else "test"
        self.split_dir = os.path.join(self.data_root, split)
        if not os.path.isdir(self.split_dir):
            raise FileNotFoundError(f"[SHHA] split folder not found: {self.split_dir}")

        img_paths = []
        for ext in self.IMG_EXTS:
            img_paths.extend(glob.glob(os.path.join(self.split_dir, f"*{ext}")))
        self.img_list = sorted(img_paths)

        if len(self.img_list) == 0:
            raise FileNotFoundError(f"[SHHA] no images found in: {self.split_dir}")

        if self.patch:
            if self.patch_size is None:
                raise ValueError("[SHHA] patch=True but patch_size is None")

    def __len__(self):
        return len(self.img_list)

    def __getitem__(self, index: int):
        img_path = self.img_list[index]
        base = os.path.splitext(os.path.basename(img_path))[0]
        point_path = os.path.join(self.split_dir, f"{base}_point.txt")
        box_path = os.path.join(self.split_dir, f"{base}_box.txt")

        bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"[SHHA] failed to read image: {img_path}")
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)  # HWC uint8

        points = _read_points_txt(point_path)
        boxes = _read_boxes_txt(box_path)

        H0, W0 = img.shape[:2]
        boxes = _clip_boxes_xyxy(boxes, W0, H0)

        # 1) fixed resize
        if self.resize_to is not None:
            img, points, boxes = _resize_with_labels(img, points, boxes, self.resize_to, self.resize_to)

        # 2) flip
        if self.train and self.flip and (random.random() > 0.5):
            img, points, boxes = _random_horizontal_flip(img, points, boxes)

        pil = Image.fromarray(img)
        if self.transform is not None:
            img_t = self.transform(pil)
        else:
            img_t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0

        # -------------------------
        # target (torchvision 호환)
        # -------------------------
        target = {}

        # point task
        target["point"] = torch.from_numpy(points).float()
        target["labels"] = torch.zeros((points.shape[0],), dtype=torch.long)  # point용 object class=0

        # det task (FastRCNN expects labels in [1..] for foreground; but we define num_classes=2 => labels=1 is fg)
        target["boxes"] = torch.from_numpy(boxes).float()
        target["labels_det"] = torch.ones((boxes.shape[0],), dtype=torch.long)  # 1 = foreground

        image_id = _stable_image_id_from_name(base)
        target["image_id"] = torch.tensor([image_id], dtype=torch.long)

        # ✅ 중요: 여기서 절대 [target]로 감싸지 말 것!
        return img_t, target
