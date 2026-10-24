import argparse
import csv
import inspect
import os
import random
from pathlib import Path
from copy import deepcopy

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler

from crowd_datasets import build_dataset
from engine import train_one_epoch, evaluate_crowd_no_overlap
from models import build_model
from util.misc import nested_tensor_from_tensor_list


def get_args_parser():
    parser = argparse.ArgumentParser("P2PNet MultiTask Training", add_help=False)

    parser.add_argument("--dataset_file", default="SHHA", type=str)
    parser.add_argument("--data_root", required=True, type=str)

    parser.add_argument("--epochs", default=100, type=int)
    parser.add_argument("--batch_size", default=12, type=int)
    parser.add_argument("--val_batch_size", default=8, type=int)
    parser.add_argument("--num_workers", default=12, type=int)
    parser.add_argument("--seed", default=42, type=int)

    parser.add_argument("--backbone", default="convnextv2_base", type=str)

    parser.add_argument("--row", default=3, type=int)
    parser.add_argument("--line", default=3, type=int)
    parser.add_argument("--point_roi_size", default=11, type=int)

    parser.add_argument("--lr", default=1e-4, type=float)
    parser.add_argument("--lr_backbone", default=1e-5, type=float)
    parser.add_argument("--weight_decay", default=1e-4, type=float)
    parser.add_argument("--clip_max_norm", default=0.1, type=float)

    parser.add_argument("--set_cost_class", default=1.0, type=float)
    parser.add_argument("--set_cost_point", default=0.05, type=float)
    parser.add_argument("--point_loss_coef", default=0.0002, type=float)
    parser.add_argument("--eos_coef", default=0.5, type=float)

    parser.add_argument("--checkpoints_dir", default="", type=str)
    parser.add_argument("--gpu_id", default=0, type=int)
    parser.add_argument("--eval_freq", default=5, type=int)
    parser.add_argument("--init_size", default=1024, type=int)

    parser.add_argument("--amp", action="store_true", help="Enable AMP")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume only from single_phase_final.pth if it exists.",
    )
    parser.add_argument(
        "--resume_name",
        default="last.pth",
        type=str,
        help="Unused for current resume logic; kept only for compatibility.",
    )

    parser.add_argument(
        "--force_val_det_loss_display",
        action="store_true",
        help="Force extra train-mode forward during validation to display detection losses",
    )
    parser.add_argument(
        "--persistent_workers",
        action="store_true",
        help="Enable persistent_workers for DataLoader when num_workers > 0",
    )
    parser.add_argument(
        "--prefetch_factor",
        default=2,
        type=int,
        help="prefetch_factor for DataLoader when num_workers > 0",
    )

    parser.add_argument("--max_point_rois_per_img", default=128, type=int)
    parser.add_argument("--point_roi_score_thr", default=0.05, type=float)

    parser.add_argument(
        "--schedule_mode",
        default="point_first",
        choices=["point_first", "box_first", "joint"],
        type=str,
        help=(
            "point_first: point only -> det cosine ramp, "
            "box_first: det only -> point cosine ramp, "
            "joint: both from start"
        ),
    )
    parser.add_argument("--single_phase_epochs", default=10, type=int)
    parser.add_argument("--ramp_epochs", default=10, type=int)

    parser.add_argument("--early_stopping_patience", default=10, type=int)
    parser.add_argument("--early_stopping_min_delta", default=0.0, type=float)
    parser.add_argument(
        "--early_stopping_warmup_after_joint",
        default=0,
        type=int,
        help="After both losses are fully on, wait this many additional epochs before early stopping/validation becomes active.",
    )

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
                "labels": torch.zeros((0,), dtype=torch.long, device=device),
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


def _final_loss_weights_from_schedule(schedule_mode: str):
    mode = str(schedule_mode).lower().strip()
    if mode in ("point_first", "box_first", "joint"):
        return 1.0, 1.0
    raise ValueError(f"Unknown schedule_mode: {schedule_mode}")


def _clone_state_dict_to_cpu(state_dict: dict) -> dict:
    out = {}
    for k, v in state_dict.items():
        if torch.is_tensor(v):
            out[k] = v.detach().cpu().clone()
        else:
            out[k] = deepcopy(v)
    return out


def _build_checkpoint_payload(
    model,
    optimizer,
    scaler,
    epoch: int,
    args,
    best_val_loss: float,
    amp_enabled: bool,
    epochs_no_improve: int,
):
    return {
        "model": _clone_state_dict_to_cpu(model.state_dict()),
        "optimizer": deepcopy(optimizer.state_dict()),
        "scaler": deepcopy(scaler.state_dict()) if amp_enabled and scaler is not None else None,
        "epoch": int(epoch),
        "args": vars(args),
        "best_val_loss": float(best_val_loss),
        "amp": bool(amp_enabled),
        "epochs_no_improve": int(epochs_no_improve),
    }


def load_single_phase_checkpoint_if_exists(
    model,
    optimizer,
    scaler,
    ckpt_path: Path,
    device: torch.device,
    amp_enabled: bool,
    single_phase_epochs: int,
):
    """
    Resume policy:
    - only load from single_phase_final.pth
    - start from epoch right after single phase
    - do not resume from arbitrary last/best checkpoints
    """
    if not ckpt_path.exists():
        return 0, float("inf"), False, 0

    ckpt = torch.load(str(ckpt_path), map_location=device)

    model.load_state_dict(ckpt["model"], strict=False)

    if ("optimizer" in ckpt) and (ckpt["optimizer"] is not None):
        optimizer.load_state_dict(ckpt["optimizer"])

    if amp_enabled and scaler is not None and ("scaler" in ckpt) and (ckpt["scaler"] is not None):
        scaler.load_state_dict(ckpt["scaler"])

    saved_epoch = int(ckpt.get("epoch", single_phase_epochs - 1))
    start_epoch = max(int(single_phase_epochs), saved_epoch + 1)

    best_val_loss = float("inf")
    epochs_no_improve = 0

    print(f"[resume-single] loaded checkpoint: {ckpt_path}")
    print(
        f"[resume-single] saved_epoch={saved_epoch}, "
        f"start_epoch={start_epoch}, "
        f"best_val_loss reset to inf, "
        f"epochs_no_improve reset to 0"
    )

    return start_epoch, best_val_loss, True, epochs_no_improve


def main(args):
    seed_everything(args.seed)
    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")

    loading_data = build_dataset(args)
    if loading_data is None:
        raise ValueError(f"Unknown dataset_file={args.dataset_file}")

    train_set, val_set = loading_data(args.data_root)

    train_loader_kwargs = dict(
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    val_loader_kwargs = dict(
        batch_size=args.val_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    if args.num_workers > 0:
        train_loader_kwargs["persistent_workers"] = bool(args.persistent_workers)
        train_loader_kwargs["prefetch_factor"] = int(args.prefetch_factor)
        val_loader_kwargs["persistent_workers"] = bool(args.persistent_workers)
        val_loader_kwargs["prefetch_factor"] = int(args.prefetch_factor)

    data_loader_train = DataLoader(train_set, **train_loader_kwargs)
    data_loader_val = DataLoader(val_set, **val_loader_kwargs)

    base_ckpt_dir = resolve_base_ckpt_dir(args)
    base_ckpt_dir.mkdir(parents=True, exist_ok=True)
    print(f"[ckpt] base_ckpt_dir = {base_ckpt_dir}")

    sig = inspect.signature(train_one_epoch)
    for need in ["schedule_mode", "single_phase_epochs", "ramp_epochs"]:
        if need not in sig.parameters:
            raise RuntimeError(f"engine.train_one_epoch must support {need}")

    sig2 = inspect.signature(evaluate_crowd_no_overlap)
    for need in ["schedule_mode", "single_phase_epochs", "ramp_epochs", "epoch"]:
        if need not in sig2.parameters:
            raise RuntimeError(f"engine.evaluate_crowd_no_overlap must support {need}")

    csv_header = [
        "epoch",
        "split",
        "lr",
        "schedule_mode",
        "lambda_point",
        "lambda_det",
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

    amp_enabled = bool(args.amp) and (device.type == "cuda") and torch.cuda.is_available()

    model, criterion = build_model(args, training=True)
    model.to(device)
    criterion.to(device)

    initialize_lazy_modules(model, device=device, img_size=int(args.init_size))

    param_dicts = [
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and "backbone" not in n]},
        {
            "params": [p for n, p in model.named_parameters() if p.requires_grad and "backbone" in n],
            "lr": args.lr_backbone,
        },
    ]
    optimizer = torch.optim.AdamW(param_dicts, lr=args.lr, weight_decay=args.weight_decay)
    scaler = GradScaler(enabled=amp_enabled)

    final_lambda_point, final_lambda_det = _final_loss_weights_from_schedule(args.schedule_mode)
    out_dir = (
        base_ckpt_dir
        / f"lambda_det_{final_lambda_det:.1f}"
        / f"lambda_point_{final_lambda_point:.1f}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[ckpt] out_dir = {out_dir}")

    csv_log_path = out_dir / "train_log.csv"
    _csv_init_if_needed(csv_log_path, csv_header)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("number of params:", n_params)

    last_ckpt_path = out_dir / "last.pth"
    best_ckpt_path = out_dir / "best.pth"
    single_phase_ckpt_path = out_dir / "single_phase_final.pth"

    start_epoch = 0
    best_val_loss = float("inf")
    epochs_no_improve = 0

    # best model은 메모리에만 캐시하고,
    # early stopping이 실제 trigger될 때만 best.pth로 저장
    best_ckpt_cache = None
    best_epoch = -1

    if args.resume:
        start_epoch, best_val_loss, resumed, epochs_no_improve = load_single_phase_checkpoint_if_exists(
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            ckpt_path=single_phase_ckpt_path,
            device=device,
            amp_enabled=amp_enabled,
            single_phase_epochs=args.single_phase_epochs,
        )
        if resumed:
            print(f"[resume] using single-phase checkpoint only: {single_phase_ckpt_path}")
        else:
            print(f"[resume] single-phase checkpoint not found, starting from scratch: {single_phase_ckpt_path}")

    joint_start_epoch = int(args.single_phase_epochs + args.ramp_epochs)
    early_stopping_start_epoch = int(joint_start_epoch + args.early_stopping_warmup_after_joint)

    print(f"[schedule] mode={args.schedule_mode}")
    print(f"[schedule] single_phase_epochs={args.single_phase_epochs}, ramp_epochs={args.ramp_epochs}")
    print(f"[schedule] joint_start_epoch={joint_start_epoch}")
    print(f"[schedule] early_stopping_warmup_after_joint={args.early_stopping_warmup_after_joint}")
    print(f"[schedule] validation / early stopping will start from epoch >= {early_stopping_start_epoch}")
    print("[ckpt] best.pth will be written ONLY when early stopping is actually triggered")

    if start_epoch >= args.epochs:
        print(
            f"[resume] start_epoch ({start_epoch}) >= epochs ({args.epochs}). "
            "No training will be performed."
        )
        return

    stopped_early = False

    for epoch in range(start_epoch, args.epochs):
        train_stats = train_one_epoch(
            model=model,
            criterion=criterion,
            data_loader=data_loader_train,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            max_norm=args.clip_max_norm,
            use_amp=amp_enabled,
            scaler=scaler,
            schedule_mode=args.schedule_mode,
            single_phase_epochs=args.single_phase_epochs,
            ramp_epochs=args.ramp_epochs,
        )

        lr_now = _get_optimizer_lr(optimizer)

        if isinstance(train_stats, dict):
            _csv_append(csv_log_path, [
                epoch, "train", lr_now, args.schedule_mode,
                float(train_stats.get("lambda_point", 0.0)),
                float(train_stats.get("lambda_det", 0.0)),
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

        save_checkpoint(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict() if amp_enabled else None,
                "epoch": epoch,
                "args": vars(args),
                "best_val_loss": best_val_loss,
                "amp": bool(amp_enabled),
                "epochs_no_improve": epochs_no_improve,
            },
            last_ckpt_path,
        )

        if epoch == int(args.single_phase_epochs - 1):
            save_checkpoint(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict() if amp_enabled else None,
                    "epoch": epoch,
                    "args": vars(args),
                    "amp": bool(amp_enabled),
                    "stage": "single_phase_final",
                },
                single_phase_ckpt_path,
            )
            print(f"[ckpt] saved single-phase final checkpoint: {single_phase_ckpt_path}")

        # --------------------------------------------------
        # validation은 early stopping 활성화 시점부터만 수행
        # 즉, warmup_after_joint가 끝나기 전에는 validation 자체를 안 함
        # --------------------------------------------------
        if epoch < early_stopping_start_epoch:
            print(
                f"[val] skipped at epoch {epoch} "
                f"(validation/early-stopping inactive until epoch >= {early_stopping_start_epoch})"
            )
            continue

        # early stopping 구간에 들어온 뒤에만 eval_freq 기준으로 validation
        if not ((epoch % args.eval_freq) == 0 or (epoch == args.epochs - 1)):
            continue

        val_stats = evaluate_crowd_no_overlap(
            model=model,
            criterion=criterion,
            data_loader=data_loader_val,
            device=device,
            force_det_loss_display=bool(args.force_val_det_loss_display),
            use_amp=amp_enabled,
            schedule_mode=args.schedule_mode,
            single_phase_epochs=args.single_phase_epochs,
            ramp_epochs=args.ramp_epochs,
            epoch=epoch,
        )

        val_loss = float(val_stats.get("loss", 0.0))
        print(f"[val][epoch {epoch}] loss(weighted)={val_loss:.6f}  details={val_stats}")

        if isinstance(val_stats, dict):
            _csv_append(csv_log_path, [
                epoch, "val", lr_now, args.schedule_mode,
                float(val_stats.get("lambda_point", 0.0)),
                float(val_stats.get("lambda_det", 0.0)),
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

        improved = val_loss < (best_val_loss - float(args.early_stopping_min_delta))

        if improved:
            best_val_loss = val_loss
            best_epoch = epoch

            best_ckpt_cache = _build_checkpoint_payload(
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                epoch=epoch,
                args=args,
                best_val_loss=best_val_loss,
                amp_enabled=amp_enabled,
                epochs_no_improve=epochs_no_improve,
            )

            epochs_no_improve = 0

            print(
                f"[best-cache] updated in memory at epoch {epoch} "
                f"(best_val_loss={best_val_loss:.6f})"
            )
        else:
            epochs_no_improve += 1
            print(
                f"[early-stopping] no improvement "
                f"({epochs_no_improve}/{args.early_stopping_patience}), "
                f"best={best_val_loss:.6f}, current={val_loss:.6f}"
            )

            if epochs_no_improve >= int(args.early_stopping_patience):
                if best_ckpt_cache is not None:
                    save_checkpoint(best_ckpt_cache, best_ckpt_path)
                    print(
                        f"[ckpt] saved best checkpoint ONLY because early stopping triggered: "
                        f"{best_ckpt_path} (best_epoch={best_epoch}, best_val_loss={best_val_loss:.6f})"
                    )
                else:
                    print("[ckpt] early stopping triggered but no cached best checkpoint was available")

                print(f"[early-stopping] stop training at epoch {epoch}")
                stopped_early = True
                break

    if not stopped_early:
        print("[train] finished without early stopping trigger -> best.pth was not saved by design")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        "P2PNet MultiTask Training",
        parents=[get_args_parser()],
        add_help=True,
    )
    args = parser.parse_args()
    print(args)
    main(args)