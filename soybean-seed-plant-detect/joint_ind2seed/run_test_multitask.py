import argparse
from pathlib import Path
import re
import math
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
import cv2
import time

from models import build_model


def get_args_parser():
    p = argparse.ArgumentParser("Run test for all (lambda_det, lambda_point) checkpoints")

    p.add_argument("--backbone", default="convnextv2_base")
    p.add_argument("--row", default=3, type=int)
    p.add_argument("--line", default=3, type=int)

    p.add_argument("--model_root", required=True, type=str)
    p.add_argument("--ckpt_name", default="best.pth", choices=["best.pth", "last.pth"])

    p.add_argument("--root_dir", required=True, type=str)
    p.add_argument("--output_root", required=True, type=str)

    p.add_argument("--resize", default=1024, type=int)
    p.add_argument("--point_thr", default=0.5, type=float)
    p.add_argument("--det_thr", default=0.5, type=float)
    p.add_argument("--iou_thr", default=0.5, type=float)

    p.add_argument("--gpu_id", default=0, type=int)

    p.add_argument("--gt_coord", default="auto", choices=["auto", "orig", "resized"])

    # ROI-based point branch 관련 옵션
    p.add_argument("--point_roi_size", default=11, type=int)
    p.add_argument("--max_point_rois_per_img", default=128, type=int)
    p.add_argument("--point_roi_score_thr", default=0.05, type=float)

    p.add_argument("--dry_run", action="store_true", help="Only scan checkpoints and print them, then exit")
    p.add_argument("--limit_ckpts", default=0, type=int, help="If >0, test only first N checkpoints (after sorting)")
    return p


def gather_images(root: Path):
    exts = ["*.jpg", "*.JPG", "*.jpeg", "*.JPEG", "*.png", "*.PNG", "*.bmp", "*.BMP"]
    imgs = []
    for e in exts:
        imgs += list(root.glob(e))
    return sorted(set(imgs))


def build_transform():
    return T.Compose([
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406],
                    [0.229, 0.224, 0.225])
    ])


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


def infer_gt_source_coord_system(
    gt_pts: np.ndarray,
    gt_boxes: np.ndarray,
    S: int,
    mode: str = "auto",
):
    if mode == "orig":
        return "orig"
    if mode == "resized":
        return "resized"

    maxv = 0.0
    if gt_pts.size:
        maxv = max(maxv, float(np.max(gt_pts)))
    if gt_boxes.size:
        maxv = max(maxv, float(np.max(gt_boxes)))

    if maxv <= float(S) + 2.0:
        return "resized"
    return "orig"


def convert_coords(
    pts: np.ndarray,
    boxes: np.ndarray,
    W0: int,
    H0: int,
    S: int,
    src: str,
    dst: str,
):
    if src == dst:
        return pts.copy(), boxes.copy()

    pts_out = pts.copy()
    boxes_out = boxes.copy()

    if src == "orig" and dst == "resized":
        sx = float(S) / float(W0)
        sy = float(S) / float(H0)

        if pts_out.size:
            pts_out[:, 0] *= sx
            pts_out[:, 1] *= sy

        if boxes_out.size:
            boxes_out[:, 0] *= sx
            boxes_out[:, 2] *= sx
            boxes_out[:, 1] *= sy
            boxes_out[:, 3] *= sy

    elif src == "resized" and dst == "orig":
        sx = float(W0) / float(S)
        sy = float(H0) / float(S)

        if pts_out.size:
            pts_out[:, 0] *= sx
            pts_out[:, 1] *= sy

        if boxes_out.size:
            boxes_out[:, 0] *= sx
            boxes_out[:, 2] *= sx
            boxes_out[:, 1] *= sy
            boxes_out[:, 3] *= sy
    else:
        raise ValueError(f"Unsupported conversion: {src} -> {dst}")

    return pts_out, boxes_out


def clip_points_xy(points: np.ndarray, w: int, h: int) -> np.ndarray:
    if points.size == 0:
        return points
    p = points.copy()
    p[:, 0] = np.clip(p[:, 0], 0, w - 1)
    p[:, 1] = np.clip(p[:, 1], 0, h - 1)
    return p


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


def clip_boxes_xyxy_with_scores(boxes: np.ndarray, scores: np.ndarray, w: int, h: int):
    if boxes is None or boxes.size == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    b = np.asarray(boxes, dtype=np.float32).copy().reshape(-1, 4)
    s = np.asarray(scores, dtype=np.float32).copy().reshape(-1)

    if b.shape[0] != s.shape[0]:
        raise ValueError(f"boxes count ({b.shape[0]}) != scores count ({s.shape[0]})")

    b[:, 0] = np.clip(b[:, 0], 0, w - 1)
    b[:, 2] = np.clip(b[:, 2], 0, w - 1)
    b[:, 1] = np.clip(b[:, 1], 0, h - 1)
    b[:, 3] = np.clip(b[:, 3], 0, h - 1)

    keep = (b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])
    return b[keep], s[keep]


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size == 0:
        return float("nan")
    yt = y_true.astype(np.float64)
    yp = y_pred.astype(np.float64)
    ss_res = np.sum((yt - yp) ** 2)
    ss_tot = np.sum((yt - np.mean(yt)) ** 2)
    if ss_tot <= 1e-12:
        return float("nan")
    return float(1.0 - ss_res / ss_tot)


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size == 0:
        return float("nan")
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def count_points_in_boxes(points_xy: np.ndarray, boxes_xyxy: np.ndarray) -> np.ndarray:
    if boxes_xyxy.size == 0:
        return np.zeros((0,), dtype=np.int32)
    if points_xy.size == 0:
        return np.zeros((boxes_xyxy.shape[0],), dtype=np.int32)

    pts = points_xy.astype(np.float32)
    boxes = boxes_xyxy.astype(np.float32)

    x = pts[:, 0:1]
    y = pts[:, 1:2]
    x1 = boxes[:, 0][None, :]
    y1 = boxes[:, 1][None, :]
    x2 = boxes[:, 2][None, :]
    y2 = boxes[:, 3][None, :]

    inside = (x >= x1) & (x <= x2) & (y >= y1) & (y <= y2)
    return inside.sum(axis=0).astype(np.int32)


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


def deduplicate_points(points_xy: np.ndarray, dist_thr: float = 2.0) -> np.ndarray:
    """
    ROI-based point branch는 ROI overlap 때문에 중복 point가 생길 수 있어
    간단한 거리 기반 중복 제거 수행.
    """
    if points_xy.size == 0:
        return points_xy

    pts = np.asarray(points_xy, dtype=np.float32)
    keep = []
    used = np.zeros((pts.shape[0],), dtype=bool)

    for i in range(pts.shape[0]):
        if used[i]:
            continue
        keep.append(pts[i])
        d2 = np.sum((pts - pts[i]) ** 2, axis=1)
        used |= (d2 <= (dist_thr ** 2))

    return np.asarray(keep, dtype=np.float32)


def draw_overlay_pred_only(img_bgr, pred_pts, pred_boxes, save_path: Path):
    vis = img_bgr.copy()
    for b in pred_boxes:
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
    for p in pred_pts:
        x, y = int(round(p[0])), int(round(p[1]))
        cv2.circle(vis, (x, y), 2, (0, 0, 255), -1)
    cv2.imwrite(str(save_path), vis)


def draw_overlay_with_gt(img_bgr, gt_pts, gt_boxes, pred_pts, pred_boxes, save_path: Path):
    vis = img_bgr.copy()

    for b in gt_boxes:
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 0, 0), 2)

    for p in gt_pts:
        x, y = int(round(p[0])), int(round(p[1]))
        cv2.circle(vis, (x, y), 2, (255, 255, 0), -1)

    for b in pred_boxes:
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)

    for p in pred_pts:
        x, y = int(round(p[0])), int(round(p[1]))
        cv2.circle(vis, (x, y), 2, (0, 0, 255), -1)

    cv2.imwrite(str(save_path), vis)


def write_points_txt(path: Path, pts_xy: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for (x, y) in pts_xy.astype(np.float64):
            f.write(f"{x:.6f} {y:.6f}\n")


def write_boxes_txt(path: Path, boxes_xyxy: np.ndarray, scores: np.ndarray = None):
    path.parent.mkdir(parents=True, exist_ok=True)

    boxes_xyxy = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4)

    if scores is None:
        scores = np.ones((boxes_xyxy.shape[0],), dtype=np.float64)
    else:
        scores = np.asarray(scores, dtype=np.float64).reshape(-1)

    if boxes_xyxy.shape[0] != scores.shape[0]:
        raise ValueError(f"boxes count ({boxes_xyxy.shape[0]}) != scores count ({scores.shape[0]})")

    with path.open("w", encoding="utf-8") as f:
        for (x1, y1, x2, y2), s in zip(boxes_xyxy, scores):
            f.write(f"{x1:.6f} {y1:.6f} {x2:.6f} {y2:.6f} {s:.6f}\n")


def load_model_for_ckpt(args, device, ckpt_path: Path):
    model = build_model(args, training=False)
    model = model[0] if isinstance(model, (tuple, list)) else model
    model.to(device)

    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    state = ckpt["model"] if isinstance(ckpt, dict) and ("model" in ckpt) else ckpt
    model.load_state_dict(state, strict=False)
    model.eval()
    return model


LDET_RE = re.compile(r"lambda_det_(\d+(?:\.\d+)?)")
LPT_RE = re.compile(r"lambda_point_(\d+(?:\.\d+)?)")


def discover_checkpoints(model_root: Path, ckpt_name: str):
    t0 = time.time()
    print(f"[scan] scanning checkpoints under: {model_root} (name={ckpt_name})", flush=True)

    items = []
    for ckpt_path in model_root.rglob(ckpt_name):
        if not ckpt_path.is_file():
            continue

        parts = str(ckpt_path).replace("\\", "/").split("/")
        lam_det = None
        lam_point = None

        for part in parts:
            m = LDET_RE.search(part)
            if m:
                lam_det = float(m.group(1))
            m = LPT_RE.search(part)
            if m:
                lam_point = float(m.group(1))

        if lam_det is None:
            continue
        if lam_point is None:
            lam_point = 1.0

        items.append({
            "lambda_det": float(lam_det),
            "lambda_point": float(lam_point),
            "ckpt_path": ckpt_path
        })

    items.sort(key=lambda x: (x["lambda_det"], x["lambda_point"]))
    dt = time.time() - t0
    print(f"[scan] found {len(items)} checkpoints in {dt:.2f}s", flush=True)
    return items


@torch.no_grad()
def main(args):
    print("[start] run_test_multitask.py started", flush=True)

    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    tfm = build_transform()

    test_root = Path(args.root_dir)
    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)

    imgs = gather_images(test_root)
    print(f"[info] images in {test_root}: {len(imgs)}", flush=True)
    if len(imgs) == 0:
        raise FileNotFoundError(f"No images found in {test_root}")

    model_root = Path(args.model_root)
    ckpts = discover_checkpoints(model_root, args.ckpt_name)
    if len(ckpts) == 0:
        raise FileNotFoundError(f"No checkpoints (*{args.ckpt_name}) found under: {model_root}")

    if args.dry_run:
        print("[dry_run] listing first 20 checkpoints:", flush=True)
        for it in ckpts[:20]:
            print(f"  det={it['lambda_det']:.1f} pt={it['lambda_point']:.1f}  -> {it['ckpt_path']}", flush=True)
        return

    if args.limit_ckpts and args.limit_ckpts > 0:
        ckpts = ckpts[:int(args.limit_ckpts)]
        print(f"[info] limit_ckpts applied -> using {len(ckpts)} checkpoints", flush=True)

    for item in ckpts:
        lam_det = item["lambda_det"]
        lam_point = item["lambda_point"]
        ckpt_path = item["ckpt_path"]

        combo_dir = out_root / f"lambda_det_{lam_det:.1f}" / f"lambda_point_{lam_point:.1f}"
        vis_dir = combo_dir / "vis"
        pred_box_dir = combo_dir / "pred_boxes"
        pred_points_dir = combo_dir / "pred_points"

        combo_dir.mkdir(parents=True, exist_ok=True)
        vis_dir.mkdir(parents=True, exist_ok=True)
        pred_box_dir.mkdir(parents=True, exist_ok=True)
        pred_points_dir.mkdir(parents=True, exist_ok=True)

        print("\n----------------------------------------", flush=True)
        print(f"[run] det={lam_det:.1f} pt={lam_point:.1f}", flush=True)
        print(f"[run] ckpt={ckpt_path}", flush=True)
        print(f"[run] out ={combo_dir}", flush=True)
        print("----------------------------------------", flush=True)

        model = load_model_for_ckpt(args, device, ckpt_path)

        gt_counts = []
        pred_counts = []

        obj_gt_all = []
        obj_pred_all = []

        det_tp_total = 0
        det_fp_total = 0
        det_fn_total = 0
        det_iou_list = []

        gt_boxes_per_image = {}
        all_pred_records = []

        false_image_names = []

        per_img_lines = []
        per_img_lines.append("image,gt_count,pred_count,abs_err,obj_MAE,det_TP,det_FP,det_FN,det_meanIoU")

        obj_lines = []
        obj_lines.append("image,obj_id,gt_x1,gt_y1,gt_x2,gt_y2,gt_count_obj,pred_count_obj,abs_err_obj")

        for img_path in imgs:
            base = img_path.stem
            point_path = test_root / f"{base}_point.txt"
            box_path = test_root / f"{base}_box.txt"

            gt_pts_raw = read_points_txt(point_path)
            gt_boxes_raw = read_boxes_txt(box_path)

            img0 = Image.open(img_path).convert("RGB")
            W0, H0 = img0.size

            gt_src = infer_gt_source_coord_system(
                gt_pts_raw, gt_boxes_raw, S=int(args.resize), mode=args.gt_coord
            )

            gt_pts_orig, gt_boxes_orig = convert_coords(
                gt_pts_raw, gt_boxes_raw,
                W0=W0, H0=H0, S=int(args.resize),
                src=gt_src, dst="orig"
            )
            gt_pts_resize, gt_boxes_resize = convert_coords(
                gt_pts_raw, gt_boxes_raw,
                W0=W0, H0=H0, S=int(args.resize),
                src=gt_src, dst="resized"
            )

            gt_pts_orig = clip_points_xy(gt_pts_orig, W0, H0)
            gt_boxes_orig = clip_boxes_xyxy(gt_boxes_orig, W0, H0)
            gt_pts_resize = clip_points_xy(gt_pts_resize, int(args.resize), int(args.resize))
            gt_boxes_resize = clip_boxes_xyxy(gt_boxes_resize, int(args.resize), int(args.resize))

            img_resize = img0.resize((args.resize, args.resize))
            img_t = tfm(img_resize).unsqueeze(0).to(device)

            out_pred = model(img_t)

            # -------------------------------------------------
            # Point output (ROI-based point branch 포함)
            # -------------------------------------------------
            pt_logits = out_pred["point"]["pred_logits"][0]   # [Q,2]
            pt_probs = torch.softmax(pt_logits, -1)[:, 0]
            pt_xy = out_pred["point"]["pred_points"][0][:, :2]

            sel = pt_probs > float(args.point_thr)
            pred_pts_resize = pt_xy[sel].detach().cpu().numpy().astype(np.float32)
            pred_pts_resize = clip_points_xy(pred_pts_resize, int(args.resize), int(args.resize))

            # ROI overlap으로 인한 중복 point 제거
            pred_pts_resize = deduplicate_points(pred_pts_resize, dist_thr=2.0)
            pred_cnt = int(pred_pts_resize.shape[0])

            # -------------------------------------------------
            # Detection output
            # -------------------------------------------------
            det = out_pred["det"][0] if out_pred["det"] is not None and len(out_pred["det"]) > 0 else {
                "boxes": torch.zeros((0, 4), device=device),
                "scores": torch.zeros((0,), device=device),
            }

            boxes_resize_all = det["boxes"].detach().cpu().numpy().astype(np.float32)
            scores_all = det["scores"].detach().cpu().numpy().astype(np.float32)

            keep = scores_all > float(args.det_thr)
            pred_boxes_resize = boxes_resize_all[keep] if keep.any() else np.zeros((0, 4), dtype=np.float32)
            pred_scores = scores_all[keep] if keep.any() else np.zeros((0,), dtype=np.float32)

            pred_boxes_resize, pred_scores = clip_boxes_xyxy_with_scores(
                pred_boxes_resize, pred_scores, int(args.resize), int(args.resize)
            )

            pred_pts_orig, _ = convert_coords(
                pred_pts_resize,
                np.zeros((0, 4), dtype=np.float32),
                W0=W0, H0=H0, S=int(args.resize),
                src="resized", dst="orig"
            )
            _, pred_boxes_orig = convert_coords(
                np.zeros((0, 2), dtype=np.float32),
                pred_boxes_resize,
                W0=W0, H0=H0, S=int(args.resize),
                src="resized", dst="orig"
            )

            pred_pts_orig = clip_points_xy(pred_pts_orig, W0, H0)
            pred_boxes_orig, pred_scores = clip_boxes_xyxy_with_scores(
                pred_boxes_orig, pred_scores, W0, H0
            )

            img_bgr_orig = cv2.cvtColor(np.array(img0), cv2.COLOR_RGB2BGR)

            save_pred_only = vis_dir / f"{base}_pred.jpg"
            draw_overlay_pred_only(img_bgr_orig, pred_pts_orig, pred_boxes_orig, save_pred_only)

            save_with_gt = vis_dir / f"{base}_pred_gt.jpg"
            draw_overlay_with_gt(
                img_bgr_orig,
                gt_pts_orig, gt_boxes_orig,
                pred_pts_orig, pred_boxes_orig,
                save_with_gt
            )

            pred_box_txt = pred_box_dir / f"{base}.txt"
            pred_pt_txt = pred_points_dir / f"{base}.txt"

            write_boxes_txt(pred_box_txt, pred_boxes_orig, pred_scores)
            write_points_txt(pred_pt_txt, pred_pts_orig)

            gt_cnt = int(gt_pts_orig.shape[0])
            gt_counts.append(gt_cnt)
            pred_counts.append(pred_cnt)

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

            if gt_boxes_orig.size:
                gt_obj_counts = count_points_in_boxes(gt_pts_orig, gt_boxes_orig)
                pred_obj_counts = count_points_in_boxes(pred_pts_orig, gt_boxes_orig)

                obj_mae_img = float(np.mean(np.abs(
                    pred_obj_counts.astype(np.float32) - gt_obj_counts.astype(np.float32)
                )))
                obj_gt_all.append(gt_obj_counts.astype(np.float32))
                obj_pred_all.append(pred_obj_counts.astype(np.float32))

                for oid in range(gt_boxes_orig.shape[0]):
                    x1, y1, x2, y2 = gt_boxes_orig[oid].tolist()
                    g = int(gt_obj_counts[oid])
                    pr = int(pred_obj_counts[oid])
                    ae = abs(pr - g)
                    obj_lines.append(f"{base},{oid},{x1:.3f},{y1:.3f},{x2:.3f},{y2:.3f},{g},{pr},{ae}")
            else:
                obj_mae_img = float("nan")

            per_img_lines.append(
                f"{base},{gt_cnt},{pred_cnt},{abs(gt_cnt - pred_cnt)},"
                f"{obj_mae_img if not math.isnan(obj_mae_img) else ''},"
                f"{tp},{fp},{fn},{mean_iou if not math.isnan(mean_iou) else ''}"
            )

        gt_counts_np = np.asarray(gt_counts, dtype=np.float32)
        pred_counts_np = np.asarray(pred_counts, dtype=np.float32)

        m_mae = mae(gt_counts_np, pred_counts_np)
        m_rmse = rmse(gt_counts_np, pred_counts_np)
        m_r2 = r2_score(gt_counts_np, pred_counts_np)

        if len(obj_gt_all) > 0:
            obj_gt_np = np.concatenate(obj_gt_all, axis=0)
            obj_pred_np = np.concatenate(obj_pred_all, axis=0)
            obj_mae_all = mae(obj_gt_np, obj_pred_np)
            obj_rmse_all = rmse(obj_gt_np, obj_pred_np)
            obj_r2_all = r2_score(obj_gt_np, obj_pred_np)
        else:
            obj_mae_all = float("nan")
            obj_rmse_all = float("nan")
            obj_r2_all = float("nan")

        prec = det_tp_total / max(1, (det_tp_total + det_fp_total))
        rec = det_tp_total / max(1, (det_tp_total + det_fn_total))
        f1 = (2 * prec * rec) / max(1e-12, (prec + rec))
        mean_iou_all = float(np.mean(det_iou_list)) if len(det_iou_list) else float("nan")

        det_map = compute_dataset_map(
            all_pred_records=all_pred_records,
            gt_boxes_per_image=gt_boxes_per_image,
            iou_thr=float(args.iou_thr)
        )

        (combo_dir / "metrics_per_image.csv").write_text("\n".join(per_img_lines), encoding="utf-8")
        (combo_dir / "metrics_object_level.csv").write_text("\n".join(obj_lines), encoding="utf-8")

        summary_csv = []
        summary_csv.append(
            "checkpoint,lambda_det,lambda_point,num_images,point_thr,det_thr,iou_thr,gt_coord,"
            "count_MAE,count_RMSE,count_R2,"
            "obj_count_MAE,obj_count_RMSE,obj_count_R2,"
            "det_TP,det_FP,det_FN,det_precision,det_recall,det_f1,det_mAP,det_meanIoU"
        )
        summary_csv.append(
            f"\"{ckpt_path}\",{lam_det:.1f},{lam_point:.1f},{len(imgs)},"
            f"{float(args.point_thr):.3f},{float(args.det_thr):.3f},{float(args.iou_thr):.3f},{args.gt_coord},"
            f"{m_mae:.6f},{m_rmse:.6f},{m_r2:.6f},"
            f"{obj_mae_all if not math.isnan(obj_mae_all) else float('nan'):.6f},"
            f"{obj_rmse_all if not math.isnan(obj_rmse_all) else float('nan'):.6f},"
            f"{obj_r2_all if not math.isnan(obj_r2_all) else float('nan'):.6f},"
            f"{det_tp_total},{det_fp_total},{det_fn_total},{prec:.6f},{rec:.6f},{f1:.6f},{det_map:.6f},"
            f"{mean_iou_all if not math.isnan(mean_iou_all) else float('nan'):.6f}"
        )
        (combo_dir / "metrics_summary.csv").write_text("\n".join(summary_csv), encoding="utf-8")

        false_txt = combo_dir / "false_images.txt"
        if len(false_image_names) == 0:
            false_txt.write_text("", encoding="utf-8")
        else:
            false_txt.write_text("\n".join(false_image_names), encoding="utf-8")

        print(f"[done] det={lam_det:.1f} pt={lam_point:.1f}", flush=True)


if __name__ == "__main__":
    parser = get_args_parser()
    args = parser.parse_args()
    main(args)