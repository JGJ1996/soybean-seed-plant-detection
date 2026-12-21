# run_test_multitask.py
import argparse
import re
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from box_postprocess import postprocess_boxes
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

    p.add_argument("--gpu_id", default=0, type=int)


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


def write_boxes_txt(path: Path, boxes_xyxy: np.ndarray, scores: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for (x1, y1, x2, y2), s in zip(boxes_xyxy.astype(np.float64), scores):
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

        for img_path in imgs:
            base = img_path.stem
            img0 = Image.open(img_path).convert("RGB")
            W0, H0 = img0.size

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
            pred_scores = scores[keep]

            pred_pts = scale_points_to_orig(pred_pts_resize, W0=W0, H0=H0, S=int(args.resize))
            pred_boxes = scale_boxes_to_orig(pred_boxes_resize, W0=W0, H0=H0, S=int(args.resize))
            pred_boxes, pred_scores = postprocess_boxes(pred_boxes, pred_scores, W0, H0)


            img_bgr0 = cv2.cvtColor(np.array(img0), cv2.COLOR_RGB2BGR)
            save_vis_path = vis_dir / img_path.name
            draw_overlay(img_bgr0, pred_pts, pred_boxes, save_vis_path)

            write_boxes_txt(pred_box_dir / f"{base}.txt", pred_boxes, pred_scores)
            write_points_txt(pred_point_dir / f"{base}.txt", pred_pts)

        print(f"[done] saved -> {combo_dir}", flush=True)

    print("\n✅ All checkpoints processed.", flush=True)
    print(f"Results saved under: {out_root}", flush=True)


if __name__ == "__main__":
    args = get_args_parser().parse_args()
    main(args)
