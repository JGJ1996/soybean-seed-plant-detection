# crowd_datasets/SHHA/SHHA.py
import os
import glob
import random
import zlib
from typing import Tuple, Optional, List, Dict, Any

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


def _resize_with_points(img: np.ndarray, points: np.ndarray, new_w: int, new_h: int) -> Tuple[np.ndarray, np.ndarray]:
    old_h, old_w = img.shape[:2]
    if old_w == new_w and old_h == new_h:
        return img, points

    sx = float(new_w) / float(old_w)
    sy = float(new_h) / float(old_h)

    img2 = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    if points.size > 0:
        points = points.copy()
        points[:, 0] *= sx
        points[:, 1] *= sy

    return img2, points


def _random_horizontal_flip(img: np.ndarray, points: np.ndarray):
    H, W, _ = img.shape
    img = img[:, ::-1, :].copy()
    if points.size > 0:
        points = points.copy()
        points[:, 0] = (W - 1) - points[:, 0]
    return img, points


def _crop_with_points(img: np.ndarray, points: np.ndarray, box_xyxy: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    img: HWC RGB
    points: [N,2] in original image coords
    box_xyxy: [4] float (x1,y1,x2,y2)
    return:
      crop_img: cropped RGB
      crop_pts: points inside box, shifted to crop coords
      used_box_int: int box used (x1,y1,x2,y2)
    """
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box_xyxy.astype(np.float32)

    x1 = max(0, min(W - 1, x1))
    x2 = max(0, min(W - 1, x2))
    y1 = max(0, min(H - 1, y1))
    y2 = max(0, min(H - 1, y2))

    xi1, yi1, xi2, yi2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))
    if xi2 <= xi1:
        xi2 = min(W, xi1 + 1)
    if yi2 <= yi1:
        yi2 = min(H, yi1 + 1)

    crop = img[yi1:yi2, xi1:xi2, :].copy()

    if points.size == 0:
        return crop, np.zeros((0, 2), dtype=np.float32), np.array([xi1, yi1, xi2, yi2], dtype=np.int32)

    px = points[:, 0]
    py = points[:, 1]
    keep = (px >= xi1) & (px <= xi2) & (py >= yi1) & (py <= yi2)
    sel = points[keep].copy()
    if sel.size > 0:
        sel[:, 0] -= float(xi1)
        sel[:, 1] -= float(yi1)

    return crop, sel, np.array([xi1, yi1, xi2, yi2], dtype=np.int32)


class SHHA(Dataset):
    IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")

    def __init__(
        self,
        data_root: str,
        transform=None,
        train: bool = False,
        resize_to: Optional[int] = 1024,
        flip: bool = False,
        mode: str = "full",      # "full" or "crop"
        return_vis: bool = False # test 시 True면 target["vis_img"]에 HWC uint8 포함
    ):
        self.data_root = data_root
        self.train = train
        self.transform = transform
        self.resize_to = resize_to
        self.flip = flip
        self.mode = str(mode).lower().strip()
        self.return_vis = bool(return_vis)

        if self.mode not in ("full", "crop"):
            raise ValueError(f"[SHHA] invalid mode={mode} (must be 'full' or 'crop')")

        split = "train" if train else "test"
        self.split_dir = os.path.join(self.data_root, split)
        if not os.path.isdir(self.split_dir):
            raise FileNotFoundError(f"[SHHA] split folder not found: {self.split_dir}")

        img_paths = []
        for ext in self.IMG_EXTS:
            img_paths.extend(glob.glob(os.path.join(self.split_dir, f"*{ext}")))
        img_list = sorted(img_paths)
        if len(img_list) == 0:
            raise FileNotFoundError(f"[SHHA] no images found in: {self.split_dir}")

        # crop mode: (img, box_idx, box)
        self.samples: List[Dict[str, Any]] = []
        if self.mode == "crop":
            for img_path in img_list:
                base = os.path.splitext(os.path.basename(img_path))[0]
                box_path = os.path.join(self.split_dir, f"{base}_box.txt")

                bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                H, W = bgr.shape[:2]

                boxes = _read_boxes_txt(box_path)
                boxes = _clip_boxes_xyxy(boxes, W, H)
                if boxes.size == 0:
                    continue

                for bi, b in enumerate(boxes):
                    self.samples.append({"img_path": img_path, "base": base, "box_idx": bi, "box": b})
        else:
            for img_path in img_list:
                base = os.path.splitext(os.path.basename(img_path))[0]
                self.samples.append({"img_path": img_path, "base": base})

        if len(self.samples) == 0:
            raise FileNotFoundError(f"[SHHA] no samples built (mode={self.mode}) in: {self.split_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index: int):
        s = self.samples[index]
        img_path = s["img_path"]
        base = s["base"]

        point_path = os.path.join(self.split_dir, f"{base}_point.txt")

        bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"[SHHA] failed to read image: {img_path}")
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)  # HWC uint8

        points = _read_points_txt(point_path)

        crop_box_used = None
        if self.mode == "crop":
            crop_img, crop_pts, used = _crop_with_points(img, points, s["box"])
            img = crop_img
            points = crop_pts
            crop_box_used = used

        if self.resize_to is not None:
            img, points = _resize_with_points(img, points, int(self.resize_to), int(self.resize_to))

        if self.train and self.flip and (random.random() > 0.5):
            img, points = _random_horizontal_flip(img, points)

        # transform (tensor)
        pil = Image.fromarray(img)
        if self.transform is not None:
            img_t = self.transform(pil)
        else:
            img_t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0

        target = {}
        target["point"] = torch.from_numpy(points).float()
        target["labels"] = torch.zeros((points.shape[0],), dtype=torch.long)
        target["image_id"] = torch.tensor([_stable_image_id_from_name(base)], dtype=torch.long)
        target["base"] = base
        target["mode"] = self.mode

        if self.mode == "crop":
            target["box_idx"] = int(s["box_idx"])
            if crop_box_used is not None:
                target["crop_box_xyxy"] = torch.tensor(crop_box_used, dtype=torch.long)

        # ✅ test 시각화용 (리사이즈/크롭/flip 반영된 최종 RGB uint8 HWC)
        if self.return_vis:
            target["vis_img"] = torch.from_numpy(img.copy()).to(torch.uint8)  # HWC uint8

        return img_t, target
