import os, glob, zlib
import numpy as np
import torch
from torch.utils.data import Dataset
import cv2
from PIL import Image


def read_txt(path, dim):
    if not os.path.exists(path):
        return np.zeros((0, dim), np.float32)
    arr = np.loadtxt(path, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((0, dim), np.float32)
    return arr.reshape(-1, dim)


def clip_boxes_xyxy(boxes, w, h):
    if boxes.size == 0:
        return boxes
    b = boxes.copy()
    b[:, 0] = np.clip(b[:, 0], 0, w - 1)
    b[:, 2] = np.clip(b[:, 2], 0, w - 1)
    b[:, 1] = np.clip(b[:, 1], 0, h - 1)
    b[:, 3] = np.clip(b[:, 3], 0, h - 1)
    keep = (b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])
    return b[keep]


def points_to_gaussian(points, H, W, sigma):
    heat = np.zeros((H, W), np.float32)
    if points.size == 0:
        return heat
    for x, y in points:
        x, y = int(round(x)), int(round(y))
        if 0 <= x < W and 0 <= y < H:
            heat[y, x] = 1.0
    if sigma > 0:
        heat = cv2.GaussianBlur(heat, (0, 0), sigma)
    mx = float(heat.max())
    if mx > 0:
        heat /= mx
    return heat


class SHHA(Dataset):
    def __init__(self, root, train, transform, resize_to,
                 flip=False, use_point_map=False, point_sigma=4.0):
        self.root = os.path.join(root, "train" if train else "test")
        self.transform = transform
        self.resize = int(resize_to)
        self.flip = bool(flip)
        self.use_point_map = bool(use_point_map)
        self.sigma = float(point_sigma)

        self.images = sorted(glob.glob(os.path.join(self.root, "*.jpg")))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        base = os.path.splitext(os.path.basename(img_path))[0]

        # ---- read image ----
        img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise FileNotFoundError(img_path)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        H0, W0 = img_rgb.shape[:2]  # ✅ resize 전 원본 크기

        # ---- read labels (original coords) ----
        boxes = read_txt(os.path.join(self.root, f"{base}_box.txt"), 4)  # xyxy in original
        boxes = clip_boxes_xyxy(boxes, W0, H0)

        if self.use_point_map:
            points = read_txt(os.path.join(self.root, f"{base}_point.txt"), 2)
            if points.size > 0:
                points[:, 0] = np.clip(points[:, 0], 0, W0 - 1)
                points[:, 1] = np.clip(points[:, 1], 0, H0 - 1)
        else:
            points = np.zeros((0, 2), np.float32)

        # ---- resize image ----
        img_rgb = cv2.resize(img_rgb, (self.resize, self.resize), interpolation=cv2.INTER_LINEAR)

        # ✅ resize 전 기준으로 scale 계산
        sx = self.resize / float(W0)
        sy = self.resize / float(H0)

        # ---- scale boxes/points to resized coords ----
        if boxes.size > 0:
            boxes = boxes.copy()
            boxes[:, [0, 2]] *= sx
            boxes[:, [1, 3]] *= sy
            boxes = clip_boxes_xyxy(boxes, self.resize, self.resize)

        if points.size > 0:
            points = points.copy()
            points[:, 0] *= sx
            points[:, 1] *= sy
            points[:, 0] = np.clip(points[:, 0], 0, self.resize - 1)
            points[:, 1] = np.clip(points[:, 1], 0, self.resize - 1)

        # ---- (optional) flip ----
        if self.flip:
            if np.random.rand() < 0.5:
                img_rgb = img_rgb[:, ::-1, :].copy()
                if boxes.size > 0:
                    x1 = boxes[:, 0].copy()
                    x2 = boxes[:, 2].copy()
                    boxes[:, 0] = (self.resize - 1) - x2
                    boxes[:, 2] = (self.resize - 1) - x1
                if points.size > 0:
                    points[:, 0] = (self.resize - 1) - points[:, 0]

        # ---- to tensor ----
        img_t = self.transform(Image.fromarray(img_rgb))  # (3,H,W)

        # ---- point map ----
        if self.use_point_map:
            heat = points_to_gaussian(points, self.resize, self.resize, self.sigma)  # (H,W)
            heat_t = torch.from_numpy(heat).unsqueeze(0)  # (1,H,W)
            img_t = torch.cat([img_t, heat_t], dim=0)     # (4,H,W)

        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "labels": torch.ones((len(boxes),), dtype=torch.long),
            "image_id": torch.tensor([zlib.adler32(base.encode())]),
        }
        return img_t, target
