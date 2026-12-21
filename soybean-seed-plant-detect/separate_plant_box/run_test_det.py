import argparse
from pathlib import Path
import math
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
import cv2

from box_postprocess import postprocess_boxes
from models import build_model


def get_args():
    p = argparse.ArgumentParser("run_test_det (multitask det-style)")
    p.add_argument("--ckpt_path", required=True, type=str)
    p.add_argument("--data_root", required=True, type=str)
    p.add_argument("--output_dir", required=True, type=str)

    p.add_argument("--backbone", default=None, type=str)
    p.add_argument("--row", default=2, type=int)
    p.add_argument("--line", default=2, type=int)

    p.add_argument("--resize", default=1024, type=int)
    p.add_argument("--det_thr", default=0.5, type=float)
    p.add_argument("--iou_thr", default=0.5, type=float)
    p.add_argument("--gpu_id", default=0, type=int)

    p.add_argument("--use_point_map", action="store_true")
    p.add_argument("--point_sigma", default=4.0, type=float)

    # auto: GT 좌표 최대값이 resize보다 크면 원본좌표, 아니면 resized좌표
    p.add_argument("--gt_coord", default="auto", choices=["auto", "orig", "resized"])
    return p.parse_args()


def gather_images(root: Path):
    exts = ["*.jpg", "*.JPG", "*.jpeg", "*.JPEG", "*.png", "*.PNG", "*.bmp", "*.BMP"]
    imgs = []
    for e in exts:
        imgs += list(root.glob(e))
    return sorted(set(imgs))


def build_transform():
    return T.Compose([
        T.ToTensor()
    ])

def read_boxes_txt(path: Path) -> np.ndarray:
    if not path.exists():
        return np.zeros((0, 4), dtype=np.float32)
    boxes = []
    with path.open("r", encoding="utf-8") as f:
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


def read_points_txt(path: Path) -> np.ndarray:
    if not path.exists():
        return np.zeros((0, 2), dtype=np.float32)
    pts = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            sp = line.split()
            if len(sp) < 2:
                continue
            pts.append([float(sp[0]), float(sp[1])])
    return np.asarray(pts, dtype=np.float32)


def infer_gt_source_coord_system(gt_boxes: np.ndarray, S: int, mode: str = "auto"):
    if mode == "orig":
        return "orig"
    if mode == "resized":
        return "resized"

    maxv = 0.0
    if gt_boxes.size:
        maxv = float(np.max(gt_boxes))

    if maxv <= float(S) + 2.0:
        return "resized"
    return "orig"


def convert_boxes(boxes: np.ndarray, W0: int, H0: int, S: int, src: str, dst: str):
    if src == dst:
        return boxes.copy()

    out = boxes.copy()

    if src == "orig" and dst == "resized":
        sx = float(S) / float(W0)
        sy = float(S) / float(H0)
        if out.size:
            out[:, 0] *= sx
            out[:, 2] *= sx
            out[:, 1] *= sy
            out[:, 3] *= sy

    elif src == "resized" and dst == "orig":
        sx = float(W0) / float(S)
        sy = float(H0) / float(S)
        if out.size:
            out[:, 0] *= sx
            out[:, 2] *= sx
            out[:, 1] *= sy
            out[:, 3] *= sy
    else:
        raise ValueError(f"Unsupported conversion: {src} -> {dst}")

    return out


def convert_points(points: np.ndarray, W0: int, H0: int, S: int, src: str, dst: str):
    if src == dst:
        return points.copy()

    out = points.copy()

    if src == "orig" and dst == "resized":
        sx = float(S) / float(W0)
        sy = float(S) / float(H0)
        if out.size:
            out[:, 0] *= sx
            out[:, 1] *= sy

    elif src == "resized" and dst == "orig":
        sx = float(W0) / float(S)
        sy = float(H0) / float(S)
        if out.size:
            out[:, 0] *= sx
            out[:, 1] *= sy
    else:
        raise ValueError(f"Unsupported conversion: {src} -> {dst}")

    return out


def clip_boxes_xyxy(boxes: np.ndarray, w: int, h: int) -> np.ndarray:
    if boxes.size == 0:
        return boxes
    b = boxes.copy()
    b[:, 0] = np.clip(b[:, 0], 0, w - 1)
    b[:, 2] = np.clip(b[:, 2], 0, w - 1)
    b[:, 1] = np.clip(b[:, 1], 0, h - 1)
    b[:, 3] = np.clip(b[:, 3], 0, h - 1)
    keep = (b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])
    return b[keep]


def clip_points_xy(points: np.ndarray, w: int, h: int) -> np.ndarray:
    if points.size == 0:
        return points
    p = points.copy()
    p[:, 0] = np.clip(p[:, 0], 0, w - 1)
    p[:, 1] = np.clip(p[:, 1], 0, h - 1)
    return p


def points_to_gaussian_map(points_xy: np.ndarray, h: int, w: int, sigma: float) -> np.ndarray:
    heat = np.zeros((h, w), dtype=np.float32)
    if points_xy.size == 0:
        return heat

    xs = np.rint(points_xy[:, 0]).astype(np.int32)
    ys = np.rint(points_xy[:, 1]).astype(np.int32)
    valid = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    xs = xs[valid]
    ys = ys[valid]
    heat[ys, xs] = 1.0

    if sigma > 0:
        k = int(max(3, (sigma * 6) // 2 * 2 + 1))
        heat = cv2.GaussianBlur(
            heat,
            (k, k),
            sigmaX=sigma,
            sigmaY=sigma,
            borderType=cv2.BORDER_REFLECT
        )

    mx = float(heat.max())
    if mx > 0:
        heat = heat / mx
    return heat.astype(np.float32)


def box_iou_xyxy(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.size == 0 or b.size == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float32)

    a = a.astype(np.float32)
    b = b.astype(np.float32)

    ax1 = a[:, 0:1]
    ay1 = a[:, 1:2]
    ax2 = a[:, 2:3]
    ay2 = a[:, 3:4]

    bx1 = b[:, 0][None, :]
    by1 = b[:, 1][None, :]
    bx2 = b[:, 2][None, :]
    by2 = b[:, 3][None, :]

    inter_x1 = np.maximum(ax1, bx1)
    inter_y1 = np.maximum(ay1, by1)
    inter_x2 = np.minimum(ax2, bx2)
    inter_y2 = np.minimum(ay2, by2)

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h

    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)

    union = area_a + area_b - inter + 1e-6
    return (inter / union).astype(np.float32)


def match_boxes_greedy(gt_boxes: np.ndarray, pred_boxes: np.ndarray, iou_thr: float):
    Ng = gt_boxes.shape[0]
    Np = pred_boxes.shape[0]
    if Ng == 0 and Np == 0:
        return 0, 0, 0, float("nan")
    if Ng == 0:
        return 0, Np, 0, float("nan")
    if Np == 0:
        return 0, 0, Ng, float("nan")

    ious = box_iou_xyxy(gt_boxes, pred_boxes)
    used_pred = np.zeros((Np,), dtype=bool)
    matched_ious = []
    tp = 0

    for i in range(Ng):
        j = int(np.argmax(ious[i]))
        best = float(ious[i, j])
        if best >= float(iou_thr) and not used_pred[j]:
            used_pred[j] = True
            tp += 1
            matched_ious.append(best)

    fp = int((~used_pred).sum())
    fn = int(Ng - tp)
    mean_iou = float(np.mean(matched_ious)) if len(matched_ious) else float("nan")
    return tp, fp, fn, mean_iou


def compute_ap_from_pr(recalls: np.ndarray, precisions: np.ndarray) -> float:
    if recalls.size == 0 or precisions.size == 0:
        return 0.0

    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))

    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])

    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])
    return float(ap)


def compute_dataset_map(all_pred_records, gt_boxes_per_image, iou_thr=0.5):
    total_gt = 0
    gt_used = {}
    for image_id, gts in gt_boxes_per_image.items():
        total_gt += int(len(gts))
        gt_used[image_id] = np.zeros((len(gts),), dtype=bool)

    if total_gt == 0:
        return 0.0
    if len(all_pred_records) == 0:
        return 0.0

    all_pred_records = sorted(all_pred_records, key=lambda x: float(x["score"]), reverse=True)

    tp_flags = []
    fp_flags = []

    for rec in all_pred_records:
        image_id = rec["image_id"]
        pred_box = rec["box"].reshape(1, 4).astype(np.float32)
        gt_boxes = gt_boxes_per_image.get(image_id, np.zeros((0, 4), dtype=np.float32))

        if gt_boxes.size == 0:
            tp_flags.append(0.0)
            fp_flags.append(1.0)
            continue

        ious = box_iou_xyxy(pred_box, gt_boxes)[0]
        best_idx = int(np.argmax(ious))
        best_iou = float(ious[best_idx])

        if best_iou >= float(iou_thr) and not gt_used[image_id][best_idx]:
            gt_used[image_id][best_idx] = True
            tp_flags.append(1.0)
            fp_flags.append(0.0)
        else:
            tp_flags.append(0.0)
            fp_flags.append(1.0)

    tp_flags = np.asarray(tp_flags, dtype=np.float32)
    fp_flags = np.asarray(fp_flags, dtype=np.float32)

    cum_tp = np.cumsum(tp_flags)
    cum_fp = np.cumsum(fp_flags)

    recalls = cum_tp / max(float(total_gt), 1e-12)
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)

    ap = compute_ap_from_pr(recalls, precisions)
    return float(ap)


def draw_overlay_pred_only(img_bgr, pred_boxes, save_path: Path):
    vis = img_bgr.copy()
    for b in pred_boxes:
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.imwrite(str(save_path), vis)


def draw_overlay_with_gt(img_bgr, gt_boxes, pred_boxes, save_path: Path):
    vis = img_bgr.copy()

    for b in gt_boxes:
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 0, 0), 2)

    for b in pred_boxes:
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)

    cv2.imwrite(str(save_path), vis)

def clip_boxes_xyxy_with_scores(boxes: np.ndarray, scores: np.ndarray, w: int, h: int):
    if boxes.size == 0:
        return boxes.reshape(0, 4), np.asarray(scores, dtype=np.float32).reshape(0)

    b = boxes.copy()
    s = np.asarray(scores, dtype=np.float32).copy().reshape(-1)

    b[:, 0] = np.clip(b[:, 0], 0, w - 1)
    b[:, 2] = np.clip(b[:, 2], 0, w - 1)
    b[:, 1] = np.clip(b[:, 1], 0, h - 1)
    b[:, 3] = np.clip(b[:, 3], 0, h - 1)

    keep = (b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])
    return b[keep], s[keep]

def write_boxes_txt(path: Path, boxes_xyxy: np.ndarray, scores: np.ndarray = None):
    path.parent.mkdir(parents=True, exist_ok=True)

    boxes_xyxy = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4)

    if scores is None:
        scores = np.ones((boxes_xyxy.shape[0],), dtype=np.float64)
    else:
        scores = np.asarray(scores, dtype=np.float64).reshape(-1)

    if boxes_xyxy.shape[0] != scores.shape[0]:
        raise ValueError(
            f"boxes count ({boxes_xyxy.shape[0]}) != scores count ({scores.shape[0]})"
        )

    with path.open("w", encoding="utf-8") as f:
        for (x1, y1, x2, y2), s in zip(boxes_xyxy, scores):
            f.write(f"{x1:.6f} {y1:.6f} {x2:.6f} {y2:.6f} {s:.6f}\n")


def resolve_backbone_from_ckpt(ckpt, current_backbone):
    if current_backbone is not None:
        return current_backbone

    ckpt_args = ckpt.get("args", None)
    if ckpt_args is None:
        return "convnextv2_tiny"

    if isinstance(ckpt_args, dict):
        return ckpt_args.get("backbone", "convnextv2_tiny")

    if hasattr(ckpt_args, "backbone"):
        return getattr(ckpt_args, "backbone")

    return "convnextv2_tiny"


def load_model(args, device, ckpt_path: Path):
    ckpt = torch.load(str(ckpt_path), map_location="cpu")

    args.backbone = resolve_backbone_from_ckpt(ckpt, args.backbone)

    model = build_model(args, training=False)
    model = model[0] if isinstance(model, (tuple, list)) else model
    model.to(device)

    state = ckpt["model"] if isinstance(ckpt, dict) and ("model" in ckpt) else ckpt
    model.load_state_dict(state, strict=False)
    model.eval()
    return model


@torch.no_grad()
def main(args):
    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    tfm = build_transform()

    test_root = Path(args.data_root)
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    vis_dir = out_root / "vis"
    pred_box_dir = out_root / "pred_boxes"
    vis_dir.mkdir(parents=True, exist_ok=True)
    pred_box_dir.mkdir(parents=True, exist_ok=True)

    imgs = gather_images(test_root)
    if len(imgs) == 0:
        raise FileNotFoundError(f"No images found in {test_root}")

    model = load_model(args, device, Path(args.ckpt_path))

    det_tp_total = 0
    det_fp_total = 0
    det_fn_total = 0
    det_iou_list = []

    gt_boxes_per_image = {}
    all_pred_records = []
    false_image_names = []

    per_img_lines = []
    per_img_lines.append("image,num_gt,num_pred,det_TP,det_FP,det_FN,det_meanIoU")

    for img_path in imgs:
        base = img_path.stem
        box_path = test_root / f"{base}_box.txt"
        point_path = test_root / f"{base}_point.txt"

        gt_boxes_raw = read_boxes_txt(box_path)
        gt_points_raw = read_points_txt(point_path)

        img0 = Image.open(img_path).convert("RGB")
        W0, H0 = img0.size

        gt_src = infer_gt_source_coord_system(
            gt_boxes_raw, S=int(args.resize), mode=args.gt_coord
        )

        gt_boxes_orig = convert_boxes(
            gt_boxes_raw,
            W0=W0, H0=H0, S=int(args.resize),
            src=gt_src, dst="orig"
        )
        gt_boxes_orig = clip_boxes_xyxy(gt_boxes_orig, W0, H0)

        img_resize = img0.resize((args.resize, args.resize))

        if not args.use_point_map:
            img_t = tfm(img_resize).unsqueeze(0).to(device)
        else:
            img_np = np.array(img_resize).astype(np.float32) / 255.0
            img_t = torch.from_numpy(img_np).permute(2, 0, 1)

            gt_points_resize = convert_points(
                gt_points_raw,
                W0=W0, H0=H0, S=int(args.resize),
                src=gt_src, dst="resized"
            )
            gt_points_resize = clip_points_xy(
                gt_points_resize,
                int(args.resize),
                int(args.resize)
            )

            heat = points_to_gaussian_map(
                gt_points_resize,
                h=int(args.resize),
                w=int(args.resize),
                sigma=float(args.point_sigma)
            )
            heat_t = torch.from_numpy(heat).unsqueeze(0)

            # normalization은 여기서 하지 않음
            img_t = torch.cat([img_t, heat_t], dim=0)
            img_t = img_t.unsqueeze(0).to(device)
        out_pred = model(img_t)

        det = out_pred["det"][0] if isinstance(out_pred, dict) and "det" in out_pred else out_pred[0]
        boxes_resize_all = det["boxes"].detach().cpu().numpy().astype(np.float32)
        scores_all = det["scores"].detach().cpu().numpy().astype(np.float32)

        keep = scores_all > float(args.det_thr)
        pred_boxes_resize = boxes_resize_all[keep] if keep.any() else np.zeros((0, 4), dtype=np.float32)
        pred_scores = scores_all[keep] if keep.any() else np.zeros((0,), dtype=np.float32)

        pred_boxes_resize, pred_scores = clip_boxes_xyxy_with_scores(
            pred_boxes_resize, pred_scores, int(args.resize), int(args.resize)
        )

        pred_boxes_orig = convert_boxes(
            pred_boxes_resize,
            W0=W0, H0=H0, S=int(args.resize),
            src="resized", dst="orig"
        )

        pred_boxes_orig, pred_scores = clip_boxes_xyxy_with_scores(
            pred_boxes_orig, pred_scores, W0, H0
        )
        pred_boxes_orig, pred_scores = postprocess_boxes(pred_boxes_orig, pred_scores, W0, H0)

        save_pred_only = vis_dir / f"{base}_pred.jpg"
        save_with_gt = vis_dir / f"{base}_pred_gt.jpg"

        img_bgr_orig = cv2.cvtColor(np.array(img0), cv2.COLOR_RGB2BGR)
        draw_overlay_pred_only(img_bgr_orig, pred_boxes_orig, save_pred_only)
        draw_overlay_with_gt(img_bgr_orig, gt_boxes_orig, pred_boxes_orig, save_with_gt)

        pred_box_txt = pred_box_dir / f"{base}.txt"
        write_boxes_txt(pred_box_txt, pred_boxes_orig, pred_scores)

        tp, fp, fn, mean_iou = match_boxes_greedy(
            gt_boxes_orig, pred_boxes_orig, iou_thr=float(args.iou_thr)
        )

        det_tp_total += tp
        det_fp_total += fp
        det_fn_total += fn
        if not math.isnan(mean_iou):
            det_iou_list.append(mean_iou)

        if fp > 0 or fn > 0:
            false_image_names.append(img_path.name)

        gt_boxes_per_image[base] = gt_boxes_orig.copy()
        for b, s in zip(pred_boxes_orig, pred_scores):
            all_pred_records.append({
                "image_id": base,
                "score": float(s),
                "box": b.astype(np.float32)
            })

        per_img_lines.append(
            f"{base},{len(gt_boxes_orig)},{len(pred_boxes_orig)},{tp},{fp},{fn},{mean_iou if not math.isnan(mean_iou) else ''}"
        )

    prec = det_tp_total / max(1, (det_tp_total + det_fp_total))
    rec = det_tp_total / max(1, (det_tp_total + det_fn_total))
    f1 = (2 * prec * rec) / max(1e-12, (prec + rec))
    mean_iou_all = float(np.mean(det_iou_list)) if len(det_iou_list) else float("nan")

    det_map = compute_dataset_map(
        all_pred_records=all_pred_records,
        gt_boxes_per_image=gt_boxes_per_image,
        iou_thr=float(args.iou_thr)
    )

    (out_root / "metrics_per_image.csv").write_text("\n".join(per_img_lines), encoding="utf-8")

    summary_csv = []
    summary_csv.append(
        "checkpoint,backbone,num_images,det_thr,iou_thr,gt_coord,use_point_map,point_sigma,"
        "det_TP,det_FP,det_FN,det_precision,det_recall,det_f1,det_mAP,det_meanIoU"
    )
    summary_csv.append(
        f"\"{args.ckpt_path}\",{args.backbone},{len(imgs)},"
        f"{float(args.det_thr):.3f},{float(args.iou_thr):.3f},{args.gt_coord},"
        f"{int(args.use_point_map)},{float(args.point_sigma):.3f},"
        f"{det_tp_total},{det_fp_total},{det_fn_total},"
        f"{prec:.6f},{rec:.6f},{f1:.6f},{det_map:.6f},"
        f"{mean_iou_all if not math.isnan(mean_iou_all) else float('nan'):.6f}"
    )
    (out_root / "metrics_summary.csv").write_text("\n".join(summary_csv), encoding="utf-8")

    false_txt = out_root / "false_images.txt"
    if len(false_image_names) == 0:
        false_txt.write_text("No false images.\n", encoding="utf-8")
    else:
        false_txt.write_text("\n".join(false_image_names), encoding="utf-8")

    print("[done] saved ->", out_root)


if __name__ == "__main__":
    args = get_args()
    main(args)