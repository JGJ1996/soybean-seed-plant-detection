# run_test_crowd.py  (NEW: folder inference version)

import argparse
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from models import build_model
from util.misc import nested_tensor_from_tensor_list


# -------------------------------
# Predict
# -------------------------------
@torch.no_grad()
def predict_points(model, samples, point_thr):
    with torch.cuda.amp.autocast():
        outputs = model(samples)

    logits = outputs["pred_logits"][0]
    points = outputs["pred_points"][0]

    probs = F.softmax(logits, dim=-1)[:, 0]
    keep = probs >= point_thr
    pts = points[keep].detach().cpu().numpy().astype(np.float32)

    return pts


def save_points_txt(path: Path, pts: np.ndarray):
    with open(path, "w", encoding="utf-8") as f:
        for (x, y) in pts:
            f.write(f"{float(x):.4f} {float(y):.4f}\n")


def draw_points(img_bgr, pts, color=(0, 0, 255)):
    for (x, y) in pts:
        cv2.circle(img_bgr, (int(round(x)), int(round(y))),
                   2, color, -1, lineType=cv2.LINE_AA)
    return img_bgr


# -------------------------------
# Main
# -------------------------------
def get_args():
    p = argparse.ArgumentParser("Crowd inference on folder")
    p.add_argument("--image_dir", required=True)
    p.add_argument("--weight_path", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--resize", default=1024, type=int)
    p.add_argument("--point_thr", default=0.5, type=float)
    p.add_argument("--backbone", default="convnextv2_tiny")
    p.add_argument("--gpu_id", default=0, type=int)
    return p.parse_args()


def main():
    args = get_args()

    device = torch.device(
        f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu"
    )

    # ---------------- Model ----------------
    model, _ = build_model(args, training=False)
    model.to(device)
    model.eval()

    ckpt = torch.load(args.weight_path, map_location="cpu")
    model.load_state_dict(ckpt["model"], strict=True)

    print(f"[Model loaded] {args.weight_path}")

    # ---------------- IO ----------------
    image_dir = Path(args.image_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = list(image_dir.glob("*.jpg")) + \
                  list(image_dir.glob("*.png")) + \
                  list(image_dir.glob("*.JPG"))

    print(f"Found {len(image_paths)} images")

    # ---------------- Inference ----------------
    for img_path in image_paths:

        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue

        H0, W0 = img_bgr.shape[:2]

        # resize
        img_resized = cv2.resize(img_bgr, (args.resize, args.resize))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)

        img_tensor = torch.from_numpy(img_rgb).float() / 255.0
        img_tensor = img_tensor.permute(2, 0, 1)

        samples = nested_tensor_from_tensor_list([img_tensor]).to(device)

        # predict
        pred_pts = predict_points(model, samples, args.point_thr)

        # ---------------- Save TXT ----------------
        txt_path = output_dir / f"{img_path.stem}.txt"
        save_points_txt(txt_path, pred_pts)

        # ---------------- Save VIS ----------------
        vis_img = img_resized.copy()
        vis_img = draw_points(vis_img, pred_pts)

        out_img_path = output_dir / f"{img_path.stem}.jpg"
        cv2.imwrite(str(out_img_path), vis_img)

        print(f"[Saved] {img_path.name}  points={len(pred_pts)}")

    print("Done.")


if __name__ == "__main__":
    main()
