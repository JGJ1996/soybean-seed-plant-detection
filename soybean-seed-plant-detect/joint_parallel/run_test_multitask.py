# run_test_multitask.py
import argparse
import math
import re
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from models import build_model


def get_args_parser():
    p = argparse.ArgumentParser("Run test for all checkpoints")

    p.add_argument("--backbone", default="convnextv2_tiny")
    p.add_argument("--row", default=2, type=int)
    p.add_argument("--line", default=2, type=int)

    # 추가
    p.add_argument(
        "--use_point_on",
        default="P3",
        choices=["P2", "P3", "P4"],
        help="point detection branch input feature level",
    )

    p.add_argument("--model_root", required=True, type=str)
    p.add_argument("--ckpt_name", default="best.pth", choices=["best.pth", "last.pth", "single_stage_final.pth"])

    p.add_argument("--root_dir", required=True, type=str)
    p.add_argument("--output_root", required=True, type=str)

    p.add_argument("--resize", default=1024, type=int)
    p.add_argument("--point_thr", default=0.5, type=float)
    p.add_argument("--det_thr", default=0.5, type=float)
    p.add_argument("--iou_thr", default=0.5, type=float)

    p.add_argument("--gpu_id", default=0, type=int)

    p.add_argument("--gt_coord", default="auto", choices=["auto", "orig", "resized"])

    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--limit_ckpts", default=0, type=int)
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
            if len(sp) >= 5:
                sp = sp[-4:]
            if len(sp) < 4:
                continue
            x1, y1, x2, y2 = map(float, sp[:4])
            xmin, xmax = (x1, x2) if x1 <= x2 else (x2, x1)
            ymin, ymax = (y1, y2) if y1 <= y2 else (y2, y1)
            boxes.append([xmin, ymin, xmax, ymax])
    return np.asarray(boxes, dtype=np.float32)


def normalize_gt_to_orig(
    gt_pts: np.ndarray,
    gt_boxes: np.ndarray,
    W0: int,
    H0: int,
    S: int,
    mode: str = "auto",
):
    if mode == "orig":
        return gt_pts, gt_boxes

    need_scale = False
    if mode == "resized":
        need_scale = True
    else:
        maxv = 0.0
        if gt_pts.size:
            maxv = max(maxv, float(np.max(gt_pts)))
        if gt_boxes.size:
            maxv = max(maxv, float(np.max(gt_boxes)))
        if maxv <= float(S) + 2.0:
            need_scale = True

    if not need_scale:
        return gt_pts, gt_boxes

    sx = float(W0) / float(S)
    sy = float(H0) / float(S)

    if gt_pts.size:
        gt_pts = gt_pts.copy()
        gt_pts[:, 0] *= sx
        gt_pts[:, 1] *= sy

    if gt_boxes.size:
        gt_boxes = gt_boxes.copy()
        gt_boxes[:, 0] *= sx
        gt_boxes[:, 2] *= sx
        gt_boxes[:, 1] *= sy
        gt_boxes[:, 3] *= sy

    return gt_pts, gt_boxes


def scale_points_to_orig(pts_xy: np.ndarray, W0: int, H0: int, S: int):
    if pts_xy.size == 0:
        return pts_xy.astype(np.float32)
    out = pts_xy.copy().astype(np.float32)
    out[:, 0] *= float(W0) / float(S)
    out[:, 1] *= float(H0) / float(S)
    return out


def scale_boxes_to_orig(boxes_xyxy: np.ndarray, W0: int, H0: int, S: int):
    if boxes_xyxy.size == 0:
        return boxes_xyxy.astype(np.float32)
    out = boxes_xyxy.copy().astype(np.float32)
    out[:, 0] *= float(W0) / float(S)
    out[:, 2] *= float(W0) / float(S)
    out[:, 1] *= float(H0) / float(S)
    out[:, 3] *= float(H0) / float(S)
    return out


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


def draw_overlay(img_bgr, pred_pts, pred_boxes, save_path: Path):
    vis = img_bgr.copy()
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


def write_boxes_txt(path: Path, boxes_xyxy: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for (x1, y1, x2, y2) in boxes_xyxy.astype(np.float64):
            f.write(f"{x1:.6f} {y1:.6f} {x2:.6f} {y2:.6f}\n")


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
            lam_det = 1.0
        if lam_point is None:
            lam_point = 1.0

        items.append({
            "lambda_det": float(lam_det),
            "lambda_point": float(lam_point),
            "ckpt_path": ckpt_path,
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
            print(f"  det={it['lambda_det']:.1f} pt={it['lambda_point']:.1f} -> {it['ckpt_path']}", flush=True)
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
        pred_point_dir = combo_dir / "pred_points"

        combo_dir.mkdir(parents=True, exist_ok=True)
        vis_dir.mkdir(parents=True, exist_ok=True)
        pred_box_dir.mkdir(parents=True, exist_ok=True)
        pred_point_dir.mkdir(parents=True, exist_ok=True)

        print("\n----------------------------------------", flush=True)
        print(f"[run] det={lam_det:.1f} pt={lam_point:.1f} use_point_on={args.use_point_on}", flush=True)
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

        per_img_lines = []
        per_img_lines.append("image,gt_count,pred_count,abs_err,obj_MAE,det_TP,det_FP,det_FN,det_meanIoU")

        obj_lines = []
        obj_lines.append("image,obj_id,gt_x1,gt_y1,gt_x2,gt_y2,gt_count_obj,pred_count_obj,abs_err_obj")

        for img_path in imgs:
            base = img_path.stem
            point_path = test_root / f"{base}_point.txt"
            box_path = test_root / f"{base}_box.txt"

            gt_pts = read_points_txt(point_path)
            gt_boxes = read_boxes_txt(box_path)

            img0 = Image.open(img_path).convert("RGB")
            W0, H0 = img0.size

            gt_pts_eval, gt_boxes_eval = normalize_gt_to_orig(
                gt_pts=gt_pts,
                gt_boxes=gt_boxes,
                W0=W0,
                H0=H0,
                S=int(args.resize),
                mode=args.gt_coord,
            )

            img_resize = img0.resize((args.resize, args.resize))
            img_t = tfm(img_resize).unsqueeze(0).to(device)

            out_pred = model(img_t)

            pt_logits = out_pred["point"]["pred_logits"][0]
            pt_probs = torch.softmax(pt_logits, -1)[:, 0]
            pt_xy = out_pred["point"]["pred_points"][0][:, :2]
            sel = pt_probs > float(args.point_thr)
            pred_pts_resize = pt_xy[sel].detach().cpu().numpy().astype(np.float32)

            det_pred = out_pred["det"][0] if out_pred["det"] is not None else {}
            boxes = det_pred.get("boxes", torch.zeros((0, 4), device=device)).detach().cpu().numpy().astype(np.float32)
            scores = det_pred.get("scores", torch.zeros((0,), device=device)).detach().cpu().numpy().astype(np.float32)
            keep = scores > float(args.det_thr)
            pred_boxes_resize = boxes[keep] if keep.any() else np.zeros((0, 4), dtype=np.float32)

            pred_pts = scale_points_to_orig(pred_pts_resize, W0=W0, H0=H0, S=int(args.resize))
            pred_boxes = scale_boxes_to_orig(pred_boxes_resize, W0=W0, H0=H0, S=int(args.resize))

            pred_cnt = int(pred_pts.shape[0])

            img_bgr0 = cv2.cvtColor(np.array(img0), cv2.COLOR_RGB2BGR)
            save_vis_path = vis_dir / img_path.name
            draw_overlay(img_bgr0, pred_pts, pred_boxes, save_vis_path)

            write_boxes_txt(pred_box_dir / f"{base}.txt", pred_boxes)
            write_points_txt(pred_point_dir / f"{base}.txt", pred_pts)

            gt_cnt = int(gt_pts_eval.shape[0])
            gt_counts.append(gt_cnt)
            pred_counts.append(pred_cnt)

            tp, fp, fn, mean_iou = match_boxes_greedy(gt_boxes_eval, pred_boxes, iou_thr=float(args.iou_thr))
            det_tp_total += tp
            det_fp_total += fp
            det_fn_total += fn
            if not math.isnan(mean_iou):
                det_iou_list.append(mean_iou)

            obj_mae_img = float("nan")
            if gt_boxes_eval.size:
                gt_obj_counts = count_points_in_boxes(gt_pts_eval, gt_boxes_eval)
                pred_obj_counts = count_points_in_boxes(pred_pts, gt_boxes_eval)

                obj_mae_img = float(np.mean(np.abs(
                    pred_obj_counts.astype(np.float32) - gt_obj_counts.astype(np.float32)
                )))
                obj_gt_all.append(gt_obj_counts.astype(np.float32))
                obj_pred_all.append(pred_obj_counts.astype(np.float32))

                for oid in range(gt_boxes_eval.shape[0]):
                    x1, y1, x2, y2 = gt_boxes_eval[oid].tolist()
                    g = int(gt_obj_counts[oid])
                    pr = int(pred_obj_counts[oid])
                    ae = abs(pr - g)
                    obj_lines.append(f"{base},{oid},{x1:.3f},{y1:.3f},{x2:.3f},{y2:.3f},{g},{pr},{ae}")

            per_img_lines.append(
                f"{base},{gt_cnt},{pred_cnt},{abs(pred_cnt - gt_cnt)},"
                f"{obj_mae_img if not math.isnan(obj_mae_img) else 'nan'},"
                f"{tp},{fp},{fn},{mean_iou if not math.isnan(mean_iou) else 'nan'}"
            )

        gt_counts = np.asarray(gt_counts, dtype=np.float32)
        pred_counts = np.asarray(pred_counts, dtype=np.float32)

        m_mae = mae(gt_counts, pred_counts)
        m_rmse = rmse(gt_counts, pred_counts)
        m_r2 = r2_score(gt_counts, pred_counts)

        if len(obj_gt_all):
            obj_gt_all = np.concatenate(obj_gt_all, axis=0)
            obj_pred_all = np.concatenate(obj_pred_all, axis=0)
            obj_mae_all = mae(obj_gt_all, obj_pred_all)
            obj_rmse_all = rmse(obj_gt_all, obj_pred_all)
            obj_r2_all = r2_score(obj_gt_all, obj_pred_all)
        else:
            obj_mae_all = float("nan")
            obj_rmse_all = float("nan")
            obj_r2_all = float("nan")

        prec = det_tp_total / max(1, (det_tp_total + det_fp_total))
        rec = det_tp_total / max(1, (det_tp_total + det_fn_total))
        f1 = (2 * prec * rec) / max(1e-12, (prec + rec))
        mean_iou_all = float(np.mean(det_iou_list)) if len(det_iou_list) else float("nan")

        (combo_dir / "metrics_per_image.csv").write_text("\n".join(per_img_lines), encoding="utf-8")
        (combo_dir / "metrics_object_level.csv").write_text("\n".join(obj_lines), encoding="utf-8")

        summary_csv = []
        summary_csv.append(
            "checkpoint,lambda_det,lambda_point,use_point_on,num_images,point_thr,det_thr,iou_thr,gt_coord,"
            "count_MAE,count_RMSE,count_R2,"
            "obj_count_MAE,obj_count_RMSE,obj_count_R2,"
            "det_TP,det_FP,det_FN,det_precision,det_recall,det_f1,det_meanIoU"
        )
        summary_csv.append(
            f"\"{ckpt_path}\",{lam_det:.1f},{lam_point:.1f},{args.use_point_on},{len(imgs)},"
            f"{float(args.point_thr):.3f},{float(args.det_thr):.3f},{float(args.iou_thr):.3f},{args.gt_coord},"
            f"{m_mae:.6f},{m_rmse:.6f},{m_r2:.6f},"
            f"{obj_mae_all if not math.isnan(obj_mae_all) else float('nan'):.6f},"
            f"{obj_rmse_all if not math.isnan(obj_rmse_all) else float('nan'):.6f},"
            f"{obj_r2_all if not math.isnan(obj_r2_all) else float('nan'):.6f},"
            f"{det_tp_total},{det_fp_total},{det_fn_total},{prec:.6f},{rec:.6f},{f1:.6f},"
            f"{mean_iou_all if not math.isnan(mean_iou_all) else float('nan'):.6f}"
        )
        (combo_dir / "metrics_summary.csv").write_text("\n".join(summary_csv), encoding="utf-8")

        print(f"[done] saved -> {combo_dir}", flush=True)

    print("\n✅ All checkpoints processed.", flush=True)
    print(f"Results saved under: {out_root}", flush=True)


if __name__ == "__main__":
    args = get_args_parser().parse_args()
    main(args)