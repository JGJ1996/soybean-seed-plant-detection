"""Evaluation used in the paper: plant detection and plant-level seed counting.

Inputs
  --gt_dir       test folder of the dataset: images, <name>_box.txt (x1 y1 x2 y2), <name>_point.txt (x y)
  --pred_boxes   folder with <name>.txt, one predicted plant box per line: x1 y1 x2 y2 score
  --pred_points  folder with <name>.txt, one predicted seed point per line: x y

Procedure (identical for all six configurations)
  1. Predicted boxes are matched to ground-truth boxes greedily in descending order of score (IoU >= 0.5).
  2. Ground-truth count = annotated points inside the ground-truth box.
     Predicted count    = predicted points inside the MATCHED PREDICTED box.
     A point inside several boxes is counted for each of them.
  3. TP: matched pair; FN: unmatched ground truth (predicted count 0);
     FP: unmatched prediction (ground-truth count 0).
  4. Plants cut by the left or right image border (box edge within 30 px) are ignore regions, and in the images
     listed in neighbor_row_images.txt (non-annotated plants of adjacent rows are visible) unmatched predictions
     are not counted as FP.

The box files are evaluated as given. In the paper, rule-based post-processing was applied to the predicted
boxes before evaluation; that step is not part of this script.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
EDGE_PX = 30
IOU_THR = 0.5


def read_list(name):
    return set((HERE / name).read_text(encoding="utf-8").split())


def read_txt(path, ncol):
    rows = []
    if path.exists():
        rows = [l.split()[:ncol] for l in path.read_text().splitlines() if len(l.split()) >= ncol]
    return np.array(rows, dtype=float).reshape(-1, ncol)


def iou_matrix(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)

    def area(z):
        return (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])

    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def count_in_box(points, box):
    x, y = points[:, 0], points[:, 1]
    return int(((x >= box[0]) & (x <= box[2]) & (y >= box[1]) & (y <= box[3])).sum())


def match_images(gt_dir, box_dir, point_dir, stems=None):
    """Return one row per evaluated plant and the (score, is_tp) list used for AP50."""
    neighbor = read_list("neighbor_row_images.txt")
    if stems is None:
        stems = sorted(p.name[: -len("_box.txt")] for p in gt_dir.glob("*_box.txt"))
    rows, scored = [], []
    for stem in stems:
        image = next(p for p in gt_dir.glob(stem + ".*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        width = Image.open(image).size[0]
        gt = read_txt(gt_dir / f"{stem}_box.txt", 4)
        gt_pts = read_txt(gt_dir / f"{stem}_point.txt", 2)
        pred = read_txt(box_dir / f"{stem}.txt", 5)
        pred_pts = read_txt(point_dir / f"{stem}.txt", 2)
        pred = pred[np.argsort(-pred[:, 4])]

        ignore_gt = (gt[:, 0] <= EDGE_PX) | (gt[:, 2] >= width - EDGE_PX)
        ignore_pred = (pred[:, 0] <= EDGE_PX) | (pred[:, 2] >= width - EDGE_PX)
        if stem in neighbor:
            ignore_pred = np.ones(len(pred), bool)  # applies to unmatched predictions only

        ious = iou_matrix(pred[:, :4], gt)
        used = np.zeros(len(gt), bool)
        match = {}
        for i in range(len(pred)):
            free = np.where(~used)[0]
            if len(free) == 0:
                break
            j = free[np.argmax(ious[i, free])]
            if ious[i, j] >= IOU_THR:
                used[j] = True
                match[i] = j

        for i in range(len(pred)):
            if i in match:
                j = match[i]
                if ignore_gt[j]:
                    continue
                rows.append(("TP", stem, count_in_box(gt_pts, gt[j]), count_in_box(pred_pts, pred[i]), ious[i, j]))
                scored.append((pred[i, 4], 1))
            elif not ignore_pred[i]:
                rows.append(("FP", stem, 0, count_in_box(pred_pts, pred[i]), np.nan))
                scored.append((pred[i, 4], 0))
        for j in range(len(gt)):
            if not used[j] and not ignore_gt[j]:
                rows.append(("FN", stem, count_in_box(gt_pts, gt[j]), 0, np.nan))
    return pd.DataFrame(rows, columns=["type", "image", "gt", "pred", "iou"]), scored


def average_precision(scored, n_gt):
    """AP50: all-point interpolated area under the dataset-level precision-recall curve."""
    order = sorted(scored, key=lambda t: -t[0])
    tp = np.cumsum([t[1] for t in order])
    fp = np.cumsum([1 - t[1] for t in order])
    recall = np.r_[0, tp / n_gt, 1]
    precision = np.r_[0, tp / np.maximum(tp + fp, 1e-9), 0]
    for k in range(len(precision) - 2, -1, -1):
        precision[k] = max(precision[k], precision[k + 1])
    return float(np.sum((recall[1:] - recall[:-1]) * precision[1:]))


def detection_metrics(df, ap50=None):
    tp, fp, fn = ((df.type == t).sum() for t in ("TP", "FP", "FN"))
    p, r = tp / (tp + fp), tp / (tp + fn)
    out = {"TP": tp, "FP": fp, "FN": fn, "P": p, "R": r, "F1": 2 * p * r / (p + r), "IoU": df.iou.mean()}
    if ap50 is not None:
        out["AP50"] = ap50
    return out


def counting_metrics(df):
    """R2 is the coefficient of determination; rRMSE uses the range and rMAE the mean of the ground truth."""
    t, p = df["gt"].to_numpy(float), df["pred"].to_numpy(float)
    e = p - t
    mae, rmse = np.abs(e).mean(), np.sqrt((e ** 2).mean())
    return {"n": len(df), "R2": 1 - (e ** 2).sum() / ((t - t.mean()) ** 2).sum(), "RMSE": rmse,
            "rRMSE": rmse / (t.max() - t.min()) * 100, "MAE": mae, "rMAE": mae / t.mean() * 100,
            "Acc": 100 - mae / t.mean() * 100}


def summarize(df, scored):
    groups = {"All": df,
              "Front-lit": df[df.image.isin(read_list("front_lit_images.txt"))],
              "Backlit": df[df.image.isin(read_list("backlit_images.txt"))]}
    ap50 = average_precision(scored, int((df.type != "FP").sum()))
    rows = []
    for name, sel in groups.items():
        if sel.empty:
            continue
        row = {"group": name, **detection_metrics(sel, ap50 if name == "All" else None)}
        row.update({f"TPonly_{k}": v for k, v in counting_metrics(sel[sel.type == "TP"]).items()})
        row.update({f"Total_{k}": v for k, v in counting_metrics(sel).items()})
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt_dir", type=Path, required=True)
    ap.add_argument("--pred_boxes", type=Path, required=True)
    ap.add_argument("--pred_points", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, default=Path("eval_results"))
    args = ap.parse_args()

    df, scored = match_images(args.gt_dir, args.pred_boxes, args.pred_points)
    summary = summarize(df, scored)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_dir / "per_plant.csv", index=False)
    summary.to_csv(args.out_dir / "summary.csv", index=False)

    table = summary.set_index("group").T
    print(table.to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"\nSaved per_plant.csv and summary.csv to {args.out_dir}")


if __name__ == "__main__":
    main()
