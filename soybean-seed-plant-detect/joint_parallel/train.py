# train.py
import argparse
import csv
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader

from crowd_datasets import build_dataset
from engine import train_one_epoch, evaluate_multitask
from models import build_model
from util.misc import nested_tensor_from_tensor_list


def get_args_parser():
    parser = argparse.ArgumentParser("P2PNet MultiTask Training", add_help=False)

    parser.add_argument("--dataset_file", default="SHHA", type=str)
    parser.add_argument("--data_root", required=True, type=str)

    parser.add_argument("--epochs", default=100, type=int)
    parser.add_argument("--batch_size", default=2, type=int)
    parser.add_argument("--val_batch_size", default=2, type=int)
    parser.add_argument("--num_workers", default=8, type=int)
    parser.add_argument("--persistent_workers", action="store_true")
    parser.add_argument("--prefetch_factor", default=2, type=int)
    parser.add_argument("--seed", default=42, type=int)

    parser.add_argument("--backbone", default="convnextv2_base", type=str)
    parser.add_argument("--row", default=2, type=int)
    parser.add_argument("--line", default=2, type=int)

    # 추가: point branch에서 사용할 feature scale 선택
    parser.add_argument(
        "--use_point_on",
        default="P3",
        choices=["P2", "P3", "P4"],
        help="point detection branch input feature level",
    )

    parser.add_argument("--lr", default=1e-4, type=float)
    parser.add_argument("--lr_backbone", default=1e-5, type=float)
    parser.add_argument("--weight_decay", default=1e-4, type=float)
    parser.add_argument("--clip_max_norm", default=0.1, type=float)

    parser.add_argument("--set_cost_class", default=1.0, type=float)
    parser.add_argument("--set_cost_point", default=0.05, type=float)
    parser.add_argument("--point_loss_coef", default=0.0002, type=float)
    parser.add_argument("--eos_coef", default=0.5, type=float)

    parser.add_argument("--lambda_det", default=1.0, type=float)
    parser.add_argument("--lambda_point", default=1.0, type=float)

    parser.add_argument(
        "--lambda_schedule",
        default="point_then_box",
        choices=["point_then_box", "box_then_point"],
        help="single stage에서 먼저 켤 loss와, 이후 ramp로 켤 loss의 순서",
    )
    parser.add_argument("--loss_single_epochs", default=20, type=int)
    parser.add_argument("--loss_ramp_epochs", default=10, type=int)
    parser.add_argument("--early_stopping_warmup_after_joint", default=10, type=int)
    parser.add_argument("--early_stopping_patience", default=5, type=int)
    parser.add_argument("--early_stopping_min_delta", default=0.0, type=float)

    parser.add_argument("--checkpoints_dir", default="", type=str)
    parser.add_argument("--gpu_id", default=0, type=int)
    parser.add_argument("--eval_freq", default=1, type=int)
    parser.add_argument("--init_size", default=1024, type=int)

    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--resume", action="store_true")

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


def initialize_lazy_modules(model: torch.nn.Module, device: torch.device, img_size: int = 1024):
    was_training = model.training
    model.eval()

    dummy = torch.zeros((3, img_size, img_size), device=device)
    samples = nested_tensor_from_tensor_list([dummy])

    with torch.no_grad():
        try:
            _ = model(samples)
        except TypeError:
            empty_tp = [{
                "point": torch.zeros((0, 2), device=device),
                "labels": torch.zeros((0,), dtype=torch.long, device=device),
            }]
            empty_td = [{
                "boxes": torch.zeros((0, 4), device=device),
                "labels": torch.ones((0,), dtype=torch.long, device=device),
            }]
            _ = model(samples, targets_point=empty_tp, targets_det=empty_td)

    if was_training:
        model.train()


def resolve_base_ckpt_dir(args) -> Path:
    if args.checkpoints_dir and str(args.checkpoints_dir).strip():
        return Path(args.checkpoints_dir)

    dr = Path(args.data_root)
    base = dr.parent if dr.exists() else Path(os.path.dirname(str(dr)))
    return base / "model"


def _csv_init_if_needed(csv_path: Path, header: list):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if not csv_path.exists():
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(header)


def _csv_append(csv_path: Path, row: list):
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(row)


def _get_optimizer_lr(optimizer: torch.optim.Optimizer) -> float:
    try:
        return float(optimizer.param_groups[0]["lr"])
    except Exception:
        return float("nan")


def _build_loader(dataset, batch_size, shuffle, args):
    kwargs = dict(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )
    if args.num_workers > 0:
        kwargs["persistent_workers"] = bool(args.persistent_workers)
        kwargs["prefetch_factor"] = int(args.prefetch_factor)
    return DataLoader(**kwargs)


def cosine_ramp(progress: float) -> float:
    progress = float(max(0.0, min(1.0, progress)))
    return 0.5 * (1.0 - math.cos(math.pi * progress))


def get_epoch_loss_weights(args, epoch: int):
    det_target = float(args.lambda_det)
    point_target = float(args.lambda_point)

    single_epochs = max(0, int(args.loss_single_epochs))
    ramp_epochs = max(0, int(args.loss_ramp_epochs))

    if args.lambda_schedule == "point_then_box":
        first_name = "point"
        second_name = "det"
    else:
        first_name = "det"
        second_name = "point"

    if epoch < single_epochs:
        phase = "single"
        first_w = 1.0
        second_w = 0.0
    elif epoch < single_epochs + ramp_epochs and ramp_epochs > 0:
        phase = "ramp"
        first_w = 1.0
        ramp_progress = (epoch - single_epochs + 1) / float(ramp_epochs)
        second_w = cosine_ramp(ramp_progress)
    else:
        phase = "joint"
        first_w = 1.0
        second_w = 1.0

    eff = {"det": det_target, "point": point_target}
    if first_name == "point":
        eff["point"] = point_target * first_w
        eff["det"] = det_target * second_w
    else:
        eff["det"] = det_target * first_w
        eff["point"] = point_target * second_w

    return eff["det"], eff["point"], phase


def choose_resume_ckpt(out_dir: Path):
    single_ckpt = out_dir / "single_stage_final.pth"
    last_ckpt = out_dir / "last.pth"

    if single_ckpt.exists():
        return single_ckpt
    if last_ckpt.exists():
        return last_ckpt
    return None


def load_resume_checkpoint(model, optimizer, scaler, ckpt_path: Path, device):
    ckpt = torch.load(str(ckpt_path), map_location=device)

    model.load_state_dict(ckpt["model"], strict=False)

    if "optimizer" in ckpt and ckpt["optimizer"] is not None:
        optimizer.load_state_dict(ckpt["optimizer"])

    if scaler is not None and "scaler" in ckpt and ckpt["scaler"] is not None:
        scaler.load_state_dict(ckpt["scaler"])

    start_epoch = int(ckpt.get("epoch", -1)) + 1
    best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
    patience_counter = int(ckpt.get("patience_counter", 0))
    single_stage_saved = bool(ckpt.get("single_stage_saved", False))

    print(f"[resume] loaded: {ckpt_path}")
    print(f"[resume] start_epoch={start_epoch}, best_val_loss={best_val_loss:.6f}, patience_counter={patience_counter}")

    return start_epoch, best_val_loss, patience_counter, single_stage_saved


def main(args):
    seed_everything(args.seed)
    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")

    loading_data = build_dataset(args)
    if loading_data is None:
        raise ValueError(f"Unknown dataset_file={args.dataset_file}")

    train_set, val_set = loading_data(args.data_root)

    data_loader_train = _build_loader(train_set, args.batch_size, True, args)
    data_loader_val = _build_loader(val_set, args.val_batch_size, False, args)

    model, criterion = build_model(args, training=True)
    model.to(device)
    criterion.to(device)

    initialize_lazy_modules(model, device=device, img_size=int(args.init_size))

    param_dicts = [
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and "backbone" not in n]},
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and "backbone" in n],
         "lr": args.lr_backbone},
    ]
    optimizer = torch.optim.AdamW(param_dicts, lr=args.lr, weight_decay=args.weight_decay)

    amp_enabled = bool(args.amp) and (device.type == "cuda") and torch.cuda.is_available()
    scaler = GradScaler(enabled=amp_enabled)

    base_ckpt_dir = resolve_base_ckpt_dir(args)
    out_dir = (
        base_ckpt_dir
        / f"lambda_det_{args.lambda_det:.1f}"
        / f"lambda_point_{args.lambda_point:.1f}"
        / f"use_point_on_{args.use_point_on}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[ckpt] out_dir = {out_dir}")

    csv_log_path = out_dir / "train_log.csv"
    csv_header = [
        "epoch",
        "split",
        "phase",
        "use_point_on",
        "det_weight",
        "point_weight",
        "lr",
        "loss",
        "loss_point_raw",
        "loss_det_raw",
        "loss_point_cls",
        "loss_point_reg",
        "loss_objectness",
        "loss_rpn_box_reg",
        "loss_classifier",
        "loss_box_reg",
    ]
    _csv_init_if_needed(csv_log_path, csv_header)

    start_epoch = 0
    best_val_loss = float("inf")
    patience_counter = 0
    single_stage_saved = False

    if args.resume:
        resume_ckpt = choose_resume_ckpt(out_dir)
        if resume_ckpt is not None:
            start_epoch, best_val_loss, patience_counter, single_stage_saved = load_resume_checkpoint(
                model=model,
                optimizer=optimizer,
                scaler=scaler if amp_enabled else None,
                ckpt_path=resume_ckpt,
                device=device,
            )
        else:
            print("[resume] requested, but no single_stage_final.pth / last.pth found. start from scratch.")

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("number of params:", n_params)
    print(f"[model] use_point_on = {args.use_point_on}")

    joint_start_epoch = int(args.loss_single_epochs) + int(args.loss_ramp_epochs)
    early_stopping_start_epoch = joint_start_epoch + int(args.early_stopping_warmup_after_joint)

    print(f"[schedule] lambda_schedule={args.lambda_schedule}")
    print(f"[schedule] single_epochs={args.loss_single_epochs}, ramp_epochs={args.loss_ramp_epochs}")
    print(f"[schedule] joint_start_epoch={joint_start_epoch}")
    print(f"[schedule] early_stopping_start_epoch={early_stopping_start_epoch}")

    for epoch in range(start_epoch, args.epochs):
        eff_det, eff_point, phase = get_epoch_loss_weights(args, epoch)

        print("\n====================================================")
        print(
            f"[epoch {epoch}] phase={phase}  use_point_on={args.use_point_on}  "
            f"det_weight={eff_det:.6f}  point_weight={eff_point:.6f}"
        )
        print("====================================================")

        train_stats = train_one_epoch(
            model=model,
            criterion=criterion,
            data_loader=data_loader_train,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            max_norm=args.clip_max_norm,
            lambda_det=eff_det,
            lambda_point=eff_point,
            print_freq=10,
            use_amp=amp_enabled,
            scaler=scaler,
        )

        lr_now = _get_optimizer_lr(optimizer)

        _csv_append(csv_log_path, [
            epoch, "train", phase, args.use_point_on, eff_det, eff_point, lr_now,
            float(train_stats.get("loss", 0.0)),
            float(train_stats.get("loss_point_raw", 0.0)),
            float(train_stats.get("loss_det_raw", 0.0)),
            float(train_stats.get("loss_point_cls", 0.0)),
            float(train_stats.get("loss_point_reg", 0.0)),
            float(train_stats.get("loss_objectness", 0.0)),
            float(train_stats.get("loss_rpn_box_reg", 0.0)),
            float(train_stats.get("loss_classifier", 0.0)),
            float(train_stats.get("loss_box_reg", 0.0)),
        ])

        should_eval = (epoch % max(1, args.eval_freq) == 0) or (epoch == args.epochs - 1)
        val_stats = None
        val_loss = None

        if should_eval:
            val_stats = evaluate_multitask(
                model=model,
                criterion=criterion,
                data_loader=data_loader_val,
                device=device,
                lambda_det=eff_det,
                lambda_point=eff_point,
                print_freq=50,
                use_amp=amp_enabled,
            )

            val_loss = float(val_stats.get("loss", 0.0))
            print(f"[val][epoch {epoch}] loss={val_loss:.6f}  details={val_stats}")

            # validation에서도 box object 관련 loss 모두 기록
            _csv_append(csv_log_path, [
                epoch, "val", phase, args.use_point_on, eff_det, eff_point, lr_now,
                float(val_stats.get("loss", 0.0)),
                float(val_stats.get("loss_point_raw", 0.0)),
                float(val_stats.get("loss_det_raw", 0.0)),
                float(val_stats.get("loss_point_cls", 0.0)),
                float(val_stats.get("loss_point_reg", 0.0)),
                float(val_stats.get("loss_objectness", 0.0)),
                float(val_stats.get("loss_rpn_box_reg", 0.0)),
                float(val_stats.get("loss_classifier", 0.0)),
                float(val_stats.get("loss_box_reg", 0.0)),
            ])

        if (not single_stage_saved) and (int(args.loss_single_epochs) > 0) and (epoch == int(args.loss_single_epochs) - 1):
            save_checkpoint(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict() if amp_enabled else None,
                    "epoch": epoch,
                    "args": vars(args),
                    "best_val_loss": best_val_loss,
                    "patience_counter": patience_counter,
                    "single_stage_saved": True,
                    "phase": phase,
                },
                out_dir / "single_stage_final.pth",
            )
            single_stage_saved = True
            print(f"[ckpt] saved: {out_dir / 'single_stage_final.pth'}")

        save_checkpoint(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict() if amp_enabled else None,
                "epoch": epoch,
                "args": vars(args),
                "best_val_loss": best_val_loss,
                "patience_counter": patience_counter,
                "single_stage_saved": single_stage_saved,
                "phase": phase,
            },
            out_dir / "last.pth",
        )
        print(f"[ckpt] saved: {out_dir / 'last.pth'}")

        if should_eval and (val_loss is not None) and (epoch >= early_stopping_start_epoch):
            if val_loss < (best_val_loss - float(args.early_stopping_min_delta)):
                best_val_loss = val_loss
                patience_counter = 0
                save_checkpoint(
                    {
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scaler": scaler.state_dict() if amp_enabled else None,
                        "epoch": epoch,
                        "args": vars(args),
                        "best_val_loss": best_val_loss,
                        "patience_counter": patience_counter,
                        "single_stage_saved": single_stage_saved,
                        "phase": phase,
                    },
                    out_dir / "best.pth",
                )
                print(f"[ckpt] saved: {out_dir / 'best.pth'}")
            else:
                patience_counter += 1
                print(f"[early_stopping] no improvement -> patience {patience_counter}/{args.early_stopping_patience}")

                if patience_counter >= int(args.early_stopping_patience):
                    print("[early_stopping] triggered.")
                    break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        "P2PNet MultiTask Training",
        parents=[get_args_parser()],
        add_help=True,
    )
    args = parser.parse_args()
    print(args)
    main(args)