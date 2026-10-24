# train.py
import argparse
import csv
import inspect
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from crowd_datasets import build_dataset
from engine import train_one_epoch, evaluate_crowd_no_overlap
from models import build_model
from util.misc import nested_tensor_from_tensor_list


def get_args_parser():
    parser = argparse.ArgumentParser("P2PNet Crowd Training (full/crop)", add_help=False)

    parser.add_argument("--dataset_file", default="SHHA", type=str)
    parser.add_argument("--data_root", required=True, type=str)

    parser.add_argument("--epochs", default=20, type=int)
    parser.add_argument("--batch_size", default=1, type=int)
    parser.add_argument("--num_workers", default=0, type=int)
    parser.add_argument("--seed", default=42, type=int)

    parser.add_argument("--backbone", default="convnextv2_base", type=str)

    parser.add_argument("--lr", default=1e-4, type=float)
    parser.add_argument("--lr_backbone", default=1e-5, type=float)
    parser.add_argument("--weight_decay", default=1e-4, type=float)
    parser.add_argument("--clip_max_norm", default=0.1, type=float)

    parser.add_argument("--set_cost_class", default=1.0, type=float)
    parser.add_argument("--set_cost_point", default=0.05, type=float)
    parser.add_argument("--point_loss_coef", default=0.0002, type=float)
    parser.add_argument("--eos_coef", default=0.5, type=float)

    # ✅ 저장 폴더 (여기에 바로 best/last/csv 저장)
    parser.add_argument("--checkpoints_dir", default="", type=str)

    parser.add_argument("--gpu_id", default=0, type=int)
    parser.add_argument("--eval_freq", default=1, type=int)

    # ✅ NEW: option
    parser.add_argument("--train_mode", default="full", choices=["full", "crop"])

    # full
    parser.add_argument("--full_resize", default=1024, type=int)
    parser.add_argument("--full_flip", action="store_true")
    parser.set_defaults(full_flip=True)

    # crop
    parser.add_argument("--crop_resize", default=256, type=int)
    parser.add_argument("--crop_flip", action="store_true")
    parser.set_defaults(crop_flip=True)
    parser.add_argument("--crop_batch_mult", default=4, type=int)

    return parser


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def collate_fn(batch):
    imgs = [b[0] for b in batch]
    targets = [b[1] for b in batch]
    samples = nested_tensor_from_tensor_list(imgs)
    return samples, targets


def save_checkpoint(state: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, str(path))


def initialize_lazy_modules(model: torch.nn.Module, device: torch.device, img_size: int):
    was_training = model.training
    model.eval()
    dummy = torch.zeros((3, img_size, img_size), device=device)
    samples = nested_tensor_from_tensor_list([dummy])
    with torch.no_grad():
        _ = model(samples)
    if was_training:
        model.train()


def resolve_default_ckpt_dir(args) -> Path:
    # checkpoints_dir 미지정시: data_root 상위에 model/crowd_only
    dr = Path(args.data_root)
    base = dr.parent if dr.exists() else Path(os.path.dirname(str(dr)))
    return base / "model" / "crowd_only"


def _csv_init_if_needed(csv_path: Path, header: list):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if not csv_path.exists():
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)


def _csv_append(csv_path: Path, row: list):
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(row)


def _get_optimizer_lr(optimizer: torch.optim.Optimizer) -> float:
    try:
        return float(optimizer.param_groups[0]["lr"])
    except Exception:
        return float("nan")


def main(args):
    seed_everything(args.seed)
    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")

    loading_data = build_dataset(args)
    if loading_data is None:
        raise ValueError(f"Unknown dataset_file={args.dataset_file}")
    train_set, val_set = loading_data(args.data_root)

    # ✅ crop 모드면 batch 자동 ×4
    eff_bs = int(args.batch_size)
    if args.train_mode == "crop":
        eff_bs = int(args.batch_size) * int(args.crop_batch_mult)

    data_loader_train = DataLoader(
        train_set,
        batch_size=eff_bs,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )
    data_loader_val = DataLoader(
        val_set,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    # ✅ out_dir: checkpoints_dir 지정 시 "바로 그 폴더"
    if args.checkpoints_dir and str(args.checkpoints_dir).strip():
        out_dir = Path(args.checkpoints_dir)
    else:
        out_dir = resolve_default_ckpt_dir(args)

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[ckpt] out_dir = {out_dir}")
    print(f"[data] train_mode={args.train_mode}  effective_batch_size={eff_bs}")

    # engine signature check
    sig = inspect.signature(train_one_epoch)
    if "max_norm" not in sig.parameters:
        raise RuntimeError("engine.train_one_epoch signature mismatch")

    csv_header = ["epoch", "split", "lr", "loss", "loss_point_cls", "loss_point_reg"]
    csv_log_path = out_dir / "train_log.csv"
    _csv_init_if_needed(csv_log_path, csv_header)

    model, criterion = build_model(args, training=True)
    model.to(device)
    criterion.to(device)

    init_size = int(args.crop_resize if args.train_mode == "crop" else args.full_resize)
    initialize_lazy_modules(model, device=device, img_size=init_size)

    param_dicts = [
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and "backbone" not in n]},
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and "backbone" in n],
         "lr": args.lr_backbone},
    ]
    optimizer = torch.optim.AdamW(param_dicts, lr=args.lr, weight_decay=args.weight_decay)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("number of params:", n_params)

    best_val_loss = 1e18

    for epoch in range(args.epochs):
        train_stats = train_one_epoch(
            model=model,
            criterion=criterion,
            data_loader=data_loader_train,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            max_norm=args.clip_max_norm,
        )

        lr_now = _get_optimizer_lr(optimizer)
        _csv_append(csv_log_path, [
            epoch, "train", lr_now,
            float(train_stats.get("loss", 0.0)),
            float(train_stats.get("loss_point_cls", 0.0)),
            float(train_stats.get("loss_point_reg", 0.0)),
        ])

        save_checkpoint(
            {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch, "args": vars(args)},
            out_dir / "last.pth",
        )

        if (epoch % args.eval_freq) == 0 or (epoch == args.epochs - 1):
            val_stats = evaluate_crowd_no_overlap(
                model=model,
                criterion=criterion,
                data_loader=data_loader_val,
                device=device,
            )
            val_loss = float(val_stats.get("loss", 0.0))
            print(f"[val][epoch {epoch}] loss={val_loss:.6f}  details={val_stats}")

            _csv_append(csv_log_path, [
                epoch, "val", lr_now,
                float(val_stats.get("loss", 0.0)),
                float(val_stats.get("loss_point_cls", 0.0)),
                float(val_stats.get("loss_point_reg", 0.0)),
            ])

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(
                    {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
                     "args": vars(args), "best_val_loss": best_val_loss},
                    out_dir / "best.pth",
                )
                print(f"[ckpt] saved(best): {out_dir / 'best.pth'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser("P2PNet Crowd Training", parents=[get_args_parser()], add_help=True)
    args = parser.parse_args()
    print(args)
    main(args)
