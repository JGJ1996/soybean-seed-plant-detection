"""Seed (point) detector inference for the Separate variants.

--infer_mode full : whole image                          (Separate-Parallel, Separate-Seed2Ind)
--infer_mode crop : inside each predicted plant box        (Separate-Ind2Seed), boxes read from --box_dir

Points are saved in original image coordinates to <output_dir>/pred_points/<name>.txt.
"""
import argparse
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from models import build_model
from util.misc import nested_tensor_from_tensor_list


@torch.no_grad()
def predict_points(model, samples, point_thr):
    with torch.cuda.amp.autocast():
        outputs = model(samples)

    logits = outputs["pred_logits"][0]
    points = outputs["pred_points"][0]

    probs = F.softmax(logits, dim=-1)[:, 0]
    keep = probs >= point_thr
    pts = points[keep].detach().cpu().numpy().astype(np.float32)

    if pts.ndim == 2 and pts.shape[1] >= 2:
        pts = pts[:, :2]

    return pts


def save_points_txt(path: Path, pts: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for (x, y) in pts:
            f.write(f"{float(x):.4f} {float(y):.4f}\n")


def draw_points(img_bgr, pts, color=(0, 0, 255)):
    out = img_bgr.copy()
    for (x, y) in pts:
        cv2.circle(out, (int(round(x)), int(round(y))), 2, color, -1, lineType=cv2.LINE_AA)
    return out


def resize_points_to_original(pts_resize: np.ndarray, orig_w: int, orig_h: int, resize: int):
    if pts_resize is None or pts_resize.size == 0:
        return np.zeros((0, 2), dtype=np.float32)

    pts_orig = pts_resize.copy().astype(np.float32)
    sx = float(orig_w) / float(resize)
    sy = float(orig_h) / float(resize)

    pts_orig[:, 0] *= sx
    pts_orig[:, 1] *= sy

    pts_orig[:, 0] = np.clip(pts_orig[:, 0], 0, orig_w - 1)
    pts_orig[:, 1] = np.clip(pts_orig[:, 1], 0, orig_h - 1)
    return pts_orig


def read_boxes_txt(path: Path) -> np.ndarray:
    boxes = []
    if not path.exists():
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

    if len(boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    return np.asarray(boxes, dtype=np.float32)


def clip_boxes_xyxy(boxes: np.ndarray, w: int, h: int) -> np.ndarray:
    if boxes is None or boxes.size == 0:
        return np.zeros((0, 4), dtype=np.float32)

    boxes = boxes.copy()
    boxes[:, 0] = np.clip(boxes[:, 0], 0, w - 1)
    boxes[:, 2] = np.clip(boxes[:, 2], 0, w - 1)
    boxes[:, 1] = np.clip(boxes[:, 1], 0, h - 1)
    boxes[:, 3] = np.clip(boxes[:, 3], 0, h - 1)

    keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    return boxes[keep]


def sort_boxes_topleft_to_bottomright(boxes: np.ndarray, y_tol: int = 20) -> np.ndarray:
    """Order boxes from top-left to bottom-right: rows (y1) first, then x1."""
    if boxes is None or len(boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32)

    boxes = np.asarray(boxes, dtype=np.float32)
    order = sorted(
        range(len(boxes)),
        key=lambda i: (int(round(boxes[i][1] / y_tol)), boxes[i][0], boxes[i][1])
    )
    return boxes[order]


def crop_with_box(img_bgr: np.ndarray, box_xyxy: np.ndarray):
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = box_xyxy.astype(np.float32)

    x1 = max(0, min(w - 1, x1))
    x2 = max(0, min(w - 1, x2))
    y1 = max(0, min(h - 1, y1))
    y2 = max(0, min(h - 1, y2))

    xi1, yi1, xi2, yi2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))
    if xi2 <= xi1:
        xi2 = min(w, xi1 + 1)
    if yi2 <= yi1:
        yi2 = min(h, yi1 + 1)

    crop = img_bgr[yi1:yi2, xi1:xi2].copy()
    used_box = np.array([xi1, yi1, xi2, yi2], dtype=np.int32)
    return crop, used_box


def run_inference_on_bgr(model, img_bgr: np.ndarray, resize: int, point_thr: float, device):
    h0, w0 = img_bgr.shape[:2]

    img_resized = cv2.resize(img_bgr, (resize, resize))
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)

    img_tensor = torch.from_numpy(img_rgb).float() / 255.0
    img_tensor = img_tensor.permute(2, 0, 1)

    samples = nested_tensor_from_tensor_list([img_tensor]).to(device)

    pred_pts_resize = predict_points(model, samples, point_thr)
    pred_pts_orig = resize_points_to_original(
        pred_pts_resize,
        orig_w=w0,
        orig_h=h0,
        resize=resize
    )
    return pred_pts_orig


def offset_points_to_global(pts_local: np.ndarray, box_xyxy_int: np.ndarray, full_w: int, full_h: int):
    if pts_local is None or pts_local.size == 0:
        return np.zeros((0, 2), dtype=np.float32)

    pts = pts_local.copy().astype(np.float32)
    x1, y1, _, _ = box_xyxy_int.astype(np.int32)

    pts[:, 0] += float(x1)
    pts[:, 1] += float(y1)

    pts[:, 0] = np.clip(pts[:, 0], 0, full_w - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, full_h - 1)
    return pts


def maybe_deduplicate_points(pts: np.ndarray, dist_thr: float = 2.0) -> np.ndarray:
    if pts is None or len(pts) == 0:
        return np.zeros((0, 2), dtype=np.float32)

    kept = []
    for p in pts:
        if len(kept) == 0:
            kept.append(p)
            continue

        arr = np.asarray(kept, dtype=np.float32)
        d2 = np.sum((arr - p[None, :]) ** 2, axis=1)
        if np.min(d2) > (dist_thr ** 2):
            kept.append(p)

    return np.asarray(kept, dtype=np.float32)


def get_args():
    p = argparse.ArgumentParser("Crowd inference on folder")
    p.add_argument("--image_dir", required=True)
    p.add_argument("--weight_path", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--resize", default=1024, type=int)
    p.add_argument("--point_thr", default=0.5, type=float)
    p.add_argument("--backbone", default="convnextv2_tiny")
    p.add_argument("--gpu_id", default=0, type=int)

    p.add_argument(
        "--infer_mode",
        default="full",
        choices=["full", "crop"],
        help="full: whole-image inference, crop: inference inside each plant box"
    )
    p.add_argument(
        "--box_dir",
        default=None,
        help="folder with predicted plant boxes (<name>.txt), required for --infer_mode crop"
    )
    p.add_argument(
        "--crop_no_box",
        default="skip",
        choices=["skip", "full"],
        help="when infer_mode=crop and box txt is missing/invalid: skip or fallback to full"
    )
    p.add_argument(
        "--dedup_dist",
        default=2.0,
        type=float,
        help="distance threshold for merging duplicated points from overlapped boxes"
    )
    return p.parse_args()


def main():
    args = get_args()
    if args.infer_mode == "crop" and args.box_dir is None:
        raise SystemExit("--infer_mode crop needs --box_dir (the pred_boxes folder of the plant detector)")

    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")

    model, _ = build_model(args, training=False)
    model.to(device)
    model.eval()

    ckpt = torch.load(args.weight_path, map_location="cpu")
    model.load_state_dict(ckpt["model"], strict=True)

    print(f"[Model loaded] {args.weight_path}")
    print(f"[Infer mode] {args.infer_mode} / crop_no_box={args.crop_no_box}")

    image_dir = Path(args.image_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    vis_dir = output_dir / "vis"
    vis_crop_dir = output_dir / "vis_crop"
    pre_points_dir = output_dir / "pred_points"

    vis_dir.mkdir(parents=True, exist_ok=True)
    vis_crop_dir.mkdir(parents=True, exist_ok=True)
    pre_points_dir.mkdir(parents=True, exist_ok=True)

    image_paths = (
        list(image_dir.glob("*.jpg"))
        + list(image_dir.glob("*.png"))
        + list(image_dir.glob("*.JPG"))
        + list(image_dir.glob("*.jpeg"))
        + list(image_dir.glob("*.JPEG"))
        + list(image_dir.glob("*.PNG"))
        + list(image_dir.glob("*.bmp"))
        + list(image_dir.glob("*.BMP"))
    )
    image_paths = sorted(image_paths)

    print(f"Found {len(image_paths)} images")

    for img_path in image_paths:
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            print(f"[Skip] failed to read image: {img_path}")
            continue

        H0, W0 = img_bgr.shape[:2]
        base = img_path.stem
        box_path = Path(args.box_dir) / f"{base}.txt" if args.box_dir else None

        all_pred_pts = []

        if args.infer_mode == "full":
            print(f"[Full mode] {img_path.name}")
            pred_pts_full = run_inference_on_bgr(
                model=model,
                img_bgr=img_bgr,
                resize=args.resize,
                point_thr=args.point_thr,
                device=device
            )
            all_pred_pts.append(pred_pts_full)

        elif args.infer_mode == "crop":
            if not box_path.exists():
                if args.crop_no_box == "full":
                    print(f"[No box -> fallback full] {img_path.name}")
                    pred_pts_full = run_inference_on_bgr(
                        model=model,
                        img_bgr=img_bgr,
                        resize=args.resize,
                        point_thr=args.point_thr,
                        device=device
                    )
                    all_pred_pts.append(pred_pts_full)
                else:
                    print(f"[Skip] no box txt: {img_path.name}")
                    continue
            else:
                boxes = read_boxes_txt(box_path)
                boxes = clip_boxes_xyxy(boxes, W0, H0)
                boxes = sort_boxes_topleft_to_bottomright(boxes)

                if len(boxes) == 0:
                    if args.crop_no_box == "full":
                        print(f"[Empty box -> fallback full] {img_path.name}")
                        pred_pts_full = run_inference_on_bgr(
                            model=model,
                            img_bgr=img_bgr,
                            resize=args.resize,
                            point_thr=args.point_thr,
                            device=device
                        )
                        all_pred_pts.append(pred_pts_full)
                    else:
                        print(f"[Skip] empty/invalid box txt: {img_path.name}")
                        continue
                else:
                    print(f"[Crop mode] {img_path.name} boxes={len(boxes)}")
                    for bi, box in enumerate(boxes, start=1):
                        crop_bgr, used_box = crop_with_box(img_bgr, box)
                        if crop_bgr.size == 0:
                            continue

                        pred_pts_crop = run_inference_on_bgr(
                            model=model,
                            img_bgr=crop_bgr,
                            resize=args.resize,
                            point_thr=args.point_thr,
                            device=device
                        )

                        pred_pts_global = offset_points_to_global(
                            pred_pts_crop,
                            used_box,
                            full_w=W0,
                            full_h=H0
                        )

                        if pred_pts_global.size > 0:
                            all_pred_pts.append(pred_pts_global)

                        # also save an overlay of the local points on the crop
                        vis_crop_img = draw_points(crop_bgr, pred_pts_crop)
                        vis_crop_path = vis_crop_dir / f"{base}_{bi}.jpg"
                        cv2.imwrite(str(vis_crop_path), vis_crop_img)

                        print(
                            f"  - box[{bi}] "
                            f"xyxy=({used_box[0]}, {used_box[1]}, {used_box[2]}, {used_box[3]}) "
                            f"points={len(pred_pts_global)} "
                            f"saved={vis_crop_path.name}"
                        )

        if len(all_pred_pts) == 0:
            pred_pts_orig = np.zeros((0, 2), dtype=np.float32)
        else:
            pred_pts_orig = np.concatenate(all_pred_pts, axis=0).astype(np.float32)
            pred_pts_orig = maybe_deduplicate_points(pred_pts_orig, dist_thr=args.dedup_dist)

        txt_path = pre_points_dir / f"{base}.txt"
        save_points_txt(txt_path, pred_pts_orig)

        vis_img = draw_points(img_bgr, pred_pts_orig)
        out_img_path = vis_dir / f"{base}.jpg"
        cv2.imwrite(str(out_img_path), vis_img)

        print(f"[Saved] {img_path.name} total_points={len(pred_pts_orig)}")

    print("Done.")


if __name__ == "__main__":
    main()