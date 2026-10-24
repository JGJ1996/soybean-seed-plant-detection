import argparse
import os
import random
from pathlib import Path
import sys
import time
import csv

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler

from crowd_datasets import build_dataset
from engine import train_one_epoch, evaluate_det_loss
from models import build_model
from util.misc import collate_fn_crowd


class TeeLogger:
    def __init__(self, log_path):
        self.file = open(log_path, "a", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, msg):
        self.stdout.write(msg)
        self.file.write(msg)
        self.file.flush()

    def flush(self):
        self.stdout.flush()
        self.file.flush()


def get_args_parser():
    parser = argparse.ArgumentParser("Detection-only Training", add_help=False)

    parser.add_argument("--dataset_file", default="SHHA", type=str)
    parser.add_argument("--data_root", required=True, type=str)

    parser.add_argument("--epochs", default=20, type=int)
    parser.add_argument("--batch_size", default=1, type=int)
    parser.add_argument("--num_workers", default=0, type=int)
    parser.add_argument("--seed", default=42, type=int)

    parser.add_argument("--backbone", default="convnextv2_tiny", type=str)
    parser.add_argument("--row", default=2, type=int)
    parser.add_argument("--line", default=2, type=int)

    parser.add_argument("--lr", default=1e-4, type=float)
    parser.add_argument("--lr_backbone", default=1e-5, type=float)
    parser.add_argument("--weight_decay", default=1e-4, type=float)
    parser.add_argument("--clip_max_norm", default=0.1, type=float)

    parser.add_argument("--output_dir", default="./outputs_det", type=str)
    parser.add_argument("--gpu_id", default=0, type=int)

    parser.add_argument("--use_point_map", action="store_true")
    parser.add_argument("--point_sigma", default=4.0, type=float)

    # added
    parser.add_argument("--eval_freq", default=1, type=int,
                        help="Run validation every N epochs. 1 means every epoch.")
    parser.add_argument("--early_stopping_patience", default=0, type=int,
                        help="Number of evaluation rounds with no significant improvement before stopping. 0 disables early stopping.")
    parser.add_argument("--early_stopping_min_delta", default=0.0, type=float,
                        help="Minimum val loss improvement required to reset patience.")
    parser.add_argument("--resize", default=1024, type=int)

    return parser


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _to_float_dict(d):
    out = {}
    for k, v in d.items():
        try:
            out[k] = float(v)
        except Exception:
            pass
    return out


def _with_loss_aliases(stats):
    """
    Add alias keys so CSV/log can contain both torchvision-style names
    and user-requested names.

    Current Faster R-CNN keys:
        loss_objectness
        loss_rpn_box_reg
        loss_classifier
        loss_box_reg

    Alias keys to add:
        loss_rpn_cls
        loss_rpn_bbox
        loss_cls
        loss_bbox
    """
    s = dict(stats)

    if "loss_objectness" in s and "loss_rpn_cls" not in s:
        s["loss_rpn_cls"] = s["loss_objectness"]

    if "loss_rpn_box_reg" in s and "loss_rpn_bbox" not in s:
        s["loss_rpn_bbox"] = s["loss_rpn_box_reg"]

    if "loss_classifier" in s and "loss_cls" not in s:
        s["loss_cls"] = s["loss_classifier"]

    if "loss_box_reg" in s and "loss_bbox" not in s:
        s["loss_bbox"] = s["loss_box_reg"]

    # backward-compatible aliasing for old cascade-style stats if needed
    if "loss_cls" not in s:
        stage_cls = [s[k] for k in ("s1_loss_classifier", "s2_loss_classifier", "s3_loss_classifier") if k in s]
        if stage_cls:
            s["loss_cls"] = float(sum(stage_cls))

    if "loss_bbox" not in s:
        stage_bbox = [s[k] for k in ("s1_loss_box_reg", "s2_loss_box_reg", "s3_loss_box_reg") if k in s]
        if stage_bbox:
            s["loss_bbox"] = float(sum(stage_bbox))

    # keep rpn aliases for older naming too
    if "loss_rpn_cls" not in s and "loss_objectness" in s:
        s["loss_rpn_cls"] = s["loss_objectness"]

    if "loss_rpn_bbox" not in s and "loss_rpn_box_reg" in s:
        s["loss_rpn_bbox"] = s["loss_rpn_box_reg"]

    return s


def _sorted_loss_keys(train_stats, val_stats):
    """
    loss / lr 제외하고 CSV에 저장할 세부 metric key 목록 정렬
    """
    preferred_order = [
        # aliases requested by user
        "loss_rpn_cls",
        "loss_rpn_bbox",
        "loss_cls",
        "loss_bbox",

        # native faster rcnn names
        "loss_objectness",
        "loss_rpn_box_reg",
        "loss_classifier",
        "loss_box_reg",

        # backward compatibility for old cascade logs
        "s1_loss_classifier",
        "s1_loss_box_reg",
        "s2_loss_classifier",
        "s2_loss_box_reg",
        "s3_loss_classifier",
        "s3_loss_box_reg",
    ]

    all_keys = set(train_stats.keys()) | set(val_stats.keys())
    all_keys.discard("loss")
    all_keys.discard("lr")

    ordered = [k for k in preferred_order if k in all_keys]
    others = sorted([k for k in all_keys if k not in preferred_order])
    return ordered + others


def _format_metric_line(prefix, stats, keys):
    msg = [prefix]
    if "loss" in stats:
        msg.append(f"loss={stats['loss']:.6f}")
    for k in keys:
        if k in stats:
            msg.append(f"{k}={stats[k]:.6f}")
    return " | ".join(msg)


def main(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.eval_freq < 1:
        raise ValueError("--eval_freq must be >= 1")
    if args.early_stopping_patience < 0:
        raise ValueError("--early_stopping_patience must be >= 0")
    if args.early_stopping_min_delta < 0:
        raise ValueError("--early_stopping_min_delta must be >= 0")

    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    log_path = output_dir / "train.log"
    sys.stdout = TeeLogger(log_path)

    csv_path = output_dir / "loss_log.csv"

    print("=" * 80)
    print("Detection-only training started")
    print("Time:", time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"eval_freq={args.eval_freq}")
    print(f"early_stopping_patience={args.early_stopping_patience}")
    print(f"early_stopping_min_delta={args.early_stopping_min_delta}")
    print("=" * 80)

    loader = build_dataset(args)
    train_set, val_set = loader(args.data_root)

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_fn_crowd,
    )

    val_loader = DataLoader(
        val_set,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_fn_crowd,
    )

    model, _ = build_model(args, training=True)
    model.to(device)

    scaler = GradScaler()

    param_dicts = [
        {
            "params": [
                p for n, p in model.named_parameters()
                if p.requires_grad and "backbone" not in n
            ]
        },
        {
            "params": [
                p for n, p in model.named_parameters()
                if p.requires_grad and "backbone" in n
            ],
            "lr": args.lr_backbone,
        },
    ]

    optimizer = torch.optim.AdamW(
        param_dicts,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    best_val = float("inf")
    no_improve_count = 0
    num_evals = 0

    csv_initialized = False
    csv_file = None
    csv_writer = None
    detail_keys = None

    try:
        for epoch in range(args.epochs):
            print(f"\n--- Epoch {epoch} ---")

            train_stats = train_one_epoch(
                model,
                None,
                train_loader,
                optimizer,
                device,
                epoch,
                scaler,
                args.clip_max_norm,
                10,
            )
            train_stats = _to_float_dict(train_stats)
            train_stats = _with_loss_aliases(train_stats)

            do_eval = ((epoch + 1) % args.eval_freq == 0) or (epoch == args.epochs - 1)

            if do_eval:
                val_stats = evaluate_det_loss(
                    model,
                    val_loader,
                    device,
                    50,
                )
                val_stats = _to_float_dict(val_stats)
                val_stats = _with_loss_aliases(val_stats)
                num_evals += 1
            else:
                val_stats = {}

            train_loss = float(train_stats.get("loss", 0.0))
            val_loss = float(val_stats.get("loss", float("nan"))) if do_eval else float("nan")

            if not csv_initialized:
                detail_keys = _sorted_loss_keys(train_stats, val_stats)

                csv_file = open(csv_path, "w", newline="", encoding="utf-8")
                csv_writer = csv.writer(csv_file)

                header = ["epoch", "train_loss", "val_loss", "eval_ran"]
                header += [f"train_{k}" for k in detail_keys]
                header += [f"val_{k}" for k in detail_keys]
                csv_writer.writerow(header)
                csv_file.flush()
                csv_initialized = True

            # If new keys appear later, expand header by rebuilding CSV next time is messy.
            # So just keep initial key set. Important requested keys are added before init.
            row = [epoch, train_loss, "" if not do_eval else val_loss, int(do_eval)]
            row += [train_stats.get(k, "") for k in detail_keys]
            row += [val_stats.get(k, "") for k in detail_keys]
            csv_writer.writerow(row)
            csv_file.flush()

            ckpt = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "args": vars(args),
            }
            torch.save(ckpt, output_dir / "last.pth")

            if do_eval:
                improved = val_loss < (best_val - args.early_stopping_min_delta)

                if improved:
                    best_val = val_loss
                    no_improve_count = 0
                    torch.save(ckpt, output_dir / "best.pth")
                    print(f"[best] Updated best model at epoch {epoch}: val_loss={best_val:.6f}")
                else:
                    no_improve_count += 1

                print(
                    f"[Epoch {epoch}] "
                    f"train_loss={train_loss:.6f} "
                    f"val_loss={val_loss:.6f} "
                    f"best={best_val:.6f} "
                    f"no_improve_count={no_improve_count}"
                )
            else:
                print(
                    f"[Epoch {epoch}] "
                    f"train_loss={train_loss:.6f} "
                    f"val=SKIPPED "
                    f"(eval every {args.eval_freq} epochs)"
                )

            print(_format_metric_line("  train_detail", train_stats, detail_keys))
            if do_eval:
                print(_format_metric_line("  val_detail  ", val_stats, detail_keys))
            else:
                print("  val_detail   | skipped")

            if do_eval and args.early_stopping_patience > 0:
                if no_improve_count >= args.early_stopping_patience:
                    print(
                        f"\n[early stopping] Stop training at epoch {epoch} "
                        f"after {no_improve_count} eval rounds without improvement "
                        f"(min_delta={args.early_stopping_min_delta})."
                    )
                    break

    finally:
        if csv_file is not None:
            csv_file.close()

    print("\nTraining finished.")
    if best_val < float("inf"):
        print("Best val loss:", best_val)
    else:
        print("Best val loss: no evaluation was run.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        "Detection-only Training",
        parents=[get_args_parser()]
    )
    args = parser.parse_args()
    main(args)