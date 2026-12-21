import argparse
from pathlib import Path
import re
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
import cv2
import time

from box_postprocess import postprocess_boxes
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

    p.add_argument("--gpu_id", default=0, type=int)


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

        for img_path in imgs:
            base = img_path.stem
            img0 = Image.open(img_path).convert("RGB")
            W0, H0 = img0.size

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
            pred_boxes_orig, pred_scores = postprocess_boxes(pred_boxes_orig, pred_scores, W0, H0)

            img_bgr_orig = cv2.cvtColor(np.array(img0), cv2.COLOR_RGB2BGR)

            save_pred_only = vis_dir / f"{base}_pred.jpg"
            draw_overlay_pred_only(img_bgr_orig, pred_pts_orig, pred_boxes_orig, save_pred_only)

            pred_box_txt = pred_box_dir / f"{base}.txt"
            pred_pt_txt = pred_points_dir / f"{base}.txt"

            write_boxes_txt(pred_box_txt, pred_boxes_orig, pred_scores)
            write_points_txt(pred_pt_txt, pred_pts_orig)

        print(f"[done] det={lam_det:.1f} pt={lam_point:.1f}", flush=True)


if __name__ == "__main__":
    parser = get_args_parser()
    args = parser.parse_args()
    main(args)
