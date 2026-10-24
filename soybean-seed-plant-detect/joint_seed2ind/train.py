import argparse
import csv
import inspect
import os
import random
from pathlib import Path
import math

import numpy as np
import torch
from torch.utils.data import DataLoader

from crowd_datasets import build_dataset
from engine import train_one_epoch, evaluate_crowd_no_overlap
from models import build_model
from util.misc import nested_tensor_from_tensor_list


def normalize_lambda_pair(a, b, eps=1e-8):
    """
    (a,b)를 최대공약수로 나눈 canonical form 반환
    float 안전 처리 포함
    """
    vals = [a, b]

    if abs(a) < eps and abs(b) < eps:
        return (0.0, 0.0)

    scale = 1000000
    ints = [int(round(v * scale)) for v in vals]

    g = 0
    for v in ints:
        if v != 0:
            g = abs(v) if g == 0 else math.gcd(g, abs(v))

    if g == 0:
        return (0.0, 0.0)

    normalized = tuple(v // g for v in ints)
    return normalized


def parse_lambda_pairs(text: str):
    """
    "1:1,1:2,1:4,2:1,4:1" -> [(1.0,1.0), ...]
    order: (lambda_det, lambda_point)
    """
    pairs = []
    for token in text.split(","):
        token = token.strip()
        if not token:
            continue
        if ":" not in token:
            raise ValueError(f"Invalid lambda pair: {token}")
        a, b = token.split(":")
        lam_det = float(a.strip())
        lam_point = float(b.strip())
        pairs.append((lam_det, lam_point))

    if len(pairs) == 0:
        raise ValueError("No valid lambda pairs parsed.")
    return pairs


def cosine_ramp_0_to_1(step_idx: int, total_steps: int) -> float:
    """
    step_idx: 0-based
    total_steps: ramp 구간 epoch 수
    반환: [0,1] cosine ramp
    - total_steps == 1 이면 바로 1.0
    - step_idx == 0 에서는 0.0
    - 마지막 step에서는 1.0
    """
    if total_steps <= 0:
        return 1.0
    if total_steps == 1:
        return 1.0

    step_idx = max(0, min(step_idx, total_steps - 1))
    progress = step_idx / float(total_steps - 1)
    return 0.5 * (1.0 - math.cos(math.pi * progress))


def get_scheduled_lambdas(
    epoch: int,
    base_lambda_det: float,
    base_lambda_point: float,
    schedule: str,
    single_epochs: int,
    ramp_epochs: int,
):
    """
    schedule:
      - static
      - point_then_box
      - box_then_point
    """
    schedule = str(schedule).lower()

    if schedule == "static":
        return float(base_lambda_det), float(base_lambda_point)

    if schedule == "point_then_box":
        if epoch < single_epochs:
            return 0.0, float(base_lambda_point)

        if epoch < single_epochs + ramp_epochs:
            ramp_idx = epoch - single_epochs
            alpha = cosine_ramp_0_to_1(ramp_idx, ramp_epochs)
            return float(base_lambda_det) * alpha, float(base_lambda_point)

        return float(base_lambda_det), float(base_lambda_point)

    if schedule == "box_then_point":
        if epoch < single_epochs:
            return float(base_lambda_det), 0.0

        if epoch < single_epochs + ramp_epochs:
            ramp_idx = epoch - single_epochs
            alpha = cosine_ramp_0_to_1(ramp_idx, ramp_epochs)
            return float(base_lambda_det), float(base_lambda_point) * alpha

        return float(base_lambda_det), float(base_lambda_point)

    raise ValueError(f"Unknown lambda schedule: {schedule}")


def is_staged_single_run(args) -> bool:
    return (
        str(args.lambda_run_mode).lower() == "single"
        and str(args.lambda_schedule).lower() in ("point_then_box", "box_then_point")
    )


def get_single_stage_final_epoch(args) -> int:
    """
    single-only 구간 마지막 epoch index
    ex) loss_single_epochs=10 -> epoch 0~9 가 single-only -> return 9
    """
    return max(0, int(args.loss_single_epochs) - 1)


def get_full_loss_start_epoch(args) -> int:
    """
    두 loss가 fully active 되기 시작하는 epoch
    ex) single=10, ramp=10 -> epoch 20 부터 fully active
    """
    return int(args.loss_single_epochs) + int(args.loss_ramp_epochs)


def resolve_early_stopping_start_epoch(args) -> int:
    """
    validation / early stopping 이 실제로 시작되는 epoch를 반환.

    규칙
    - early_stopping_start_epoch >= 0 이면 그 값을 강제 사용
    - staged single-run 이면:
        full_loss_start_epoch = loss_single_epochs + loss_ramp_epochs
        early_stopping_start_epoch = full_loss_start_epoch + early_stopping_full_warmup_epochs
    - 그 외는 0 epoch부터 가능
    """
    # 사용자가 직접 지정한 경우 최우선
    if int(args.early_stopping_start_epoch) >= 0:
        return int(args.early_stopping_start_epoch)

    # staged single-run 에서만 full warmup 이후부터 validation/early stopping 시작
    if is_staged_single_run(args):
        full_loss_start_epoch = int(args.loss_single_epochs) + int(args.loss_ramp_epochs)
        return full_loss_start_epoch + int(args.early_stopping_full_warmup_epochs)

    # static / pairs 등은 기존처럼 처음부터 가능
    return 0


def should_run_validation(epoch: int, total_epochs: int, eval_freq: int, early_stopping_start_epoch: int) -> bool:
    """
    validation은 early stopping 시작 epoch 이후부터만 수행.
    그리고 eval_freq는 early_stopping_start_epoch 기준으로 다시 센다.

    예:
      early_stopping_start_epoch = 30, eval_freq = 2
      -> 30, 32, 34, ... , 마지막 epoch에서 val 수행
    """
    last_epoch = total_epochs - 1

    if epoch < early_stopping_start_epoch:
        return False

    if epoch == last_epoch:
        return True

    if eval_freq <= 0:
        return False

    return ((epoch - early_stopping_start_epoch) % eval_freq) == 0


def get_args_parser():
    parser = argparse.ArgumentParser("P2PNet MultiTask Training", add_help=False)

    parser.add_argument("--dataset_file", default="SHHA", type=str)
    parser.add_argument("--data_root", required=True, type=str)

    parser.add_argument("--epochs", default=100, type=int)
    parser.add_argument("--batch_size", default=1, type=int)
    parser.add_argument("--val_batch_size", default=1, type=int)
    parser.add_argument("--num_workers", default=0, type=int)
    parser.add_argument("--persistent_workers", action="store_true")
    parser.add_argument("--prefetch_factor", default=2, type=int)
    parser.add_argument("--seed", default=42, type=int)

    parser.add_argument("--backbone", default="convnextv2_base", type=str)

    # multi-reference points
    parser.add_argument("--row", default=3, type=int)
    parser.add_argument("--line", default=3, type=int)
    parser.add_argument("--use_point_on", default="P2", choices=["P2", "P3", "P4"])

    parser.add_argument("--lr", default=1e-4, type=float)
    parser.add_argument("--lr_backbone", default=1e-5, type=float)
    parser.add_argument("--weight_decay", default=1e-4, type=float)
    parser.add_argument("--clip_max_norm", default=0.1, type=float)

    parser.add_argument("--set_cost_class", default=1.0, type=float)
    parser.add_argument("--set_cost_point", default=0.05, type=float)
    parser.add_argument("--point_loss_coef", default=0.0002, type=float)
    parser.add_argument("--eos_coef", default=0.5, type=float)

    # task weights: legacy multi-run mode
    parser.add_argument(
        "--lambda_pairs",
        default="1:1,1:2,1:4,2:1,4:1",
        type=str,
        help="Comma-separated det:point ratios, e.g. 1:1,1:2,1:4,2:1,4:1",
    )
    parser.add_argument("--skip_all_zero", action="store_true")

    # task weights: new single-run mode
    parser.add_argument(
        "--lambda_run_mode",
        default="pairs",
        choices=["pairs", "single"],
        help="pairs: iterate over --lambda_pairs, single: use one lambda_det/lambda_point pair only",
    )
    parser.add_argument("--lambda_det", default=1.0, type=float)
    parser.add_argument("--lambda_point", default=1.0, type=float)
    parser.add_argument(
        "--lambda_schedule",
        default="static",
        choices=["static", "point_then_box", "box_then_point"],
        help="single 모드에서 epoch별 loss weight scheduling 방식",
    )
    parser.add_argument(
        "--loss_single_epochs",
        default=10,
        type=int,
        help="point_then_box / box_then_point 에서 처음 한 loss만 단독 활성화할 epoch 수",
    )
    parser.add_argument(
        "--loss_ramp_epochs",
        default=10,
        type=int,
        help="반대쪽 loss를 cosine으로 0->base_lambda 까지 올릴 epoch 수",
    )

    parser.add_argument(
        "--early_stopping_full_warmup_epochs",
        default=10,
        type=int,
        help="두 loss가 fully active 된 뒤 early stopping을 유예할 epoch 수",
    )

    parser.add_argument("--checkpoints_dir", default="", type=str)

    parser.add_argument("--gpu_id", default=0, type=int)
    parser.add_argument("--eval_freq", default=3, type=int)
    parser.add_argument("--init_size", default=1024, type=int)

    # AMP
    parser.add_argument("--amp", action="store_true", help="Enable PyTorch AMP (autocast)")
    parser.add_argument("--amp_dtype", default="fp16", choices=["fp16", "bf16"], help="autocast dtype (cuda only)")

    # resume
    parser.add_argument(
        "--resume",
        action="store_true",
        help="staged single-run(point_then_box / box_then_point)에서 single_stage_final.pth만 이용하여 재개",
    )
    parser.add_argument("--resume_name", default="last.pth", type=str)

    # val extra forward control
    parser.add_argument("--force_val_det_loss_display", action="store_true")

    # early stopping
    parser.add_argument("--early_stopping_patience", default=4, type=int)
    parser.add_argument("--early_stopping_min_delta", default=0.0, type=float)
    parser.add_argument(
        "--early_stopping_start_epoch",
        default=-1,
        type=int,
        help="-1 이면 lambda schedule 및 full-warmup에 맞춰 자동 계산",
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
                "labels": torch.zeros((0,), dtype=torch.long, device=device)
            }]
            empty_td = [{
                "boxes": torch.zeros((0, 4), device=device),
                "labels": torch.zeros((0,), dtype=torch.long, device=device)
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


def _build_dataloader_kwargs(args, batch_size, shuffle):
    kwargs = dict(
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    if int(args.num_workers) > 0:
        kwargs["persistent_workers"] = bool(args.persistent_workers)
        kwargs["prefetch_factor"] = int(args.prefetch_factor)

    return kwargs


def _load_checkpoint_common(model, optimizer, scaler, use_scaler, device, ckpt_path: Path):
    print(f"[resume] loading: {ckpt_path}")
    ckpt = torch.load(str(ckpt_path), map_location=device)

    state_dict = ckpt.get("model", ckpt)
    model.load_state_dict(state_dict, strict=False)

    if "optimizer" in ckpt and ckpt["optimizer"] is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
        print("[resume] optimizer restored")

    if use_scaler and ("scaler" in ckpt) and (ckpt["scaler"] is not None):
        try:
            scaler.load_state_dict(ckpt["scaler"])
            print("[resume] scaler restored")
        except Exception as e:
            print(f"[resume] scaler restore skipped: {e}")

    return ckpt


def _load_resume_if_possible(
    args,
    out_dir: Path,
    model,
    optimizer,
    scaler,
    use_scaler: bool,
    device,
):
    if not bool(args.resume):
        return 0, float("inf")

    # resume은 이제 staged single-run 전용
    if not is_staged_single_run(args):
        print("[resume] ignored: resume is only supported for staged single-run (point_then_box / box_then_point)")
        return 0, float("inf")

    resume_path = out_dir / "single_stage_final.pth"
    if not resume_path.exists():
        print(f"[resume] single-stage checkpoint not found: {resume_path} -> start from scratch")
        return 0, float("inf")

    _ = _load_checkpoint_common(
        model=model,
        optimizer=optimizer,
        scaler=scaler,
        use_scaler=use_scaler,
        device=device,
        ckpt_path=resume_path,
    )

    start_epoch = int(args.loss_single_epochs)
    best_val_loss = float("inf")

    print(f"[resume] resumed from single-stage-final only")
    print(f"[resume] start_epoch={start_epoch}")
    print(f"[resume] best_val_loss reset to inf")

    return start_epoch, best_val_loss


def build_run_specs(args):
    mode = str(args.lambda_run_mode).lower()

    if mode == "single":
        return [{
            "base_lambda_det": float(args.lambda_det),
            "base_lambda_point": float(args.lambda_point),
            "schedule": str(args.lambda_schedule).lower(),
        }]

    lambda_pairs = parse_lambda_pairs(args.lambda_pairs)
    run_specs = []
    seen = set()

    for lam_det, lam_point in lambda_pairs:
        key = normalize_lambda_pair(float(lam_det), float(lam_point))
        if key in seen:
            print(f"[skip ratio-duplicate] {lam_det}:{lam_point} -> canonical {key}")
            continue
        seen.add(key)

        if lam_det == 0.0 and lam_point == 0.0 and args.skip_all_zero:
            print("[skip] (0,0) because --skip_all_zero is set")
            continue

        run_specs.append({
            "base_lambda_det": float(lam_det),
            "base_lambda_point": float(lam_point),
            "schedule": "static",
        })

    return run_specs


def main(args):
    seed_everything(args.seed)
    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")

    loading_data = build_dataset(args)
    if loading_data is None:
        raise ValueError(f"Unknown dataset_file={args.dataset_file}")

    train_set, val_set = loading_data(args.data_root)

    data_loader_train = DataLoader(
        train_set,
        **_build_dataloader_kwargs(args, batch_size=args.batch_size, shuffle=True),
    )
    data_loader_val = DataLoader(
        val_set,
        **_build_dataloader_kwargs(args, batch_size=args.val_batch_size, shuffle=False),
    )

    base_ckpt_dir = resolve_base_ckpt_dir(args)
    base_ckpt_dir.mkdir(parents=True, exist_ok=True)
    print(f"[ckpt] base_ckpt_dir = {base_ckpt_dir}")

    sig = inspect.signature(train_one_epoch)
    for need in ["lambda_det", "lambda_point", "use_amp", "amp_dtype", "scaler"]:
        if need not in sig.parameters:
            raise RuntimeError(f"engine.train_one_epoch must support {need}")

    sig2 = inspect.signature(evaluate_crowd_no_overlap)
    for need in ["lambda_det", "lambda_point", "use_amp", "amp_dtype", "force_det_loss_display"]:
        if need not in sig2.parameters:
            raise RuntimeError(f"engine.evaluate_crowd_no_overlap must support {need}")

    csv_header = [
        "epoch",
        "split",
        "base_lambda_det",
        "base_lambda_point",
        "active_lambda_det",
        "active_lambda_point",
        "lambda_schedule",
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
        "amp_scale",
    ]

    use_amp = bool(args.amp) and (device.type == "cuda")
    use_scaler = use_amp and (str(args.amp_dtype).lower() == "fp16")
    scaler = torch.cuda.amp.GradScaler(enabled=bool(use_scaler))

    early_stopping_start_epoch = resolve_early_stopping_start_epoch(args)
    full_loss_start_epoch = get_full_loss_start_epoch(args) if is_staged_single_run(args) else None
    single_stage_final_epoch = get_single_stage_final_epoch(args) if is_staged_single_run(args) else None

    print(f"[amp] enabled={use_amp}  dtype={args.amp_dtype}  scaler={scaler.is_enabled() if device.type == 'cuda' else False}")
    print(f"[loader] train_bs={args.batch_size} val_bs={args.val_batch_size} workers={args.num_workers} persistent={args.persistent_workers} prefetch={args.prefetch_factor if args.num_workers > 0 else 'N/A'}")
    print(f"[val] force_val_det_loss_display={args.force_val_det_loss_display}")
    print(f"[lambda] run_mode={args.lambda_run_mode} schedule={args.lambda_schedule} single_epochs={args.loss_single_epochs} ramp_epochs={args.loss_ramp_epochs}")
    if is_staged_single_run(args):
        print(f"[lambda] single_stage_final_epoch={single_stage_final_epoch}")
        print(f"[lambda] full_loss_start_epoch={full_loss_start_epoch}")
        print(f"[early_stopping] full_warmup_epochs={args.early_stopping_full_warmup_epochs}")
        print(f"[early_stopping] validation/early-stop will start from epoch {early_stopping_start_epoch}")
    print(f"[early_stopping] patience={args.early_stopping_patience} min_delta={args.early_stopping_min_delta} start_epoch={early_stopping_start_epoch}")

    run_specs = build_run_specs(args)

    if len(run_specs) == 0:
        raise RuntimeError("No valid lambda run specs found.")

    for run_spec in run_specs:
        base_lam_det = float(run_spec["base_lambda_det"])
        base_lam_point = float(run_spec["base_lambda_point"])
        lambda_schedule = str(run_spec["schedule"]).lower()

        print("\n=======================================")
        print(f" Training: base_lambda_det={base_lam_det:.4f} / base_lambda_point={base_lam_point:.4f} / schedule={lambda_schedule}")
        print("=======================================\n")

        model, criterion = build_model(args, training=True)
        model.to(device)
        criterion.to(device)

        initialize_lazy_modules(model, device=device, img_size=int(args.init_size))

        param_dicts = [
            {"params": [p for n, p in model.named_parameters() if p.requires_grad and "backbone" not in n]},
            {"params": [p for n, p in model.named_parameters() if p.requires_grad and "backbone" in n], "lr": args.lr_backbone},
        ]
        optimizer = torch.optim.AdamW(param_dicts, lr=args.lr, weight_decay=args.weight_decay)

        # 저장 폴더 구조: lambda_det_x.x/lambda_point_x.x
        out_dir = (
            base_ckpt_dir
            / f"lambda_det_{base_lam_det:.1f}"
            / f"lambda_point_{base_lam_point:.1f}"
        )

        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[ckpt] out_dir = {out_dir}")

        csv_log_path = out_dir / "train_log.csv"
        _csv_init_if_needed(csv_log_path, csv_header)

        start_epoch, best_val_loss = _load_resume_if_possible(
            args=args,
            out_dir=out_dir,
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            use_scaler=use_scaler,
            device=device,
        )

        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print("number of params:", n_params)

        no_improve_count = 0

        for epoch in range(start_epoch, args.epochs):
            active_lam_det, active_lam_point = get_scheduled_lambdas(
                epoch=epoch,
                base_lambda_det=base_lam_det,
                base_lambda_point=base_lam_point,
                schedule=lambda_schedule,
                single_epochs=int(args.loss_single_epochs),
                ramp_epochs=int(args.loss_ramp_epochs),
            )

            print(
                f"[epoch {epoch}] "
                f"base(det={base_lam_det:.4f}, point={base_lam_point:.4f}) -> "
                f"active(det={active_lam_det:.6f}, point={active_lam_point:.6f})"
            )

            train_stats = train_one_epoch(
                model=model,
                criterion=criterion,
                data_loader=data_loader_train,
                optimizer=optimizer,
                device=device,
                epoch=epoch,
                max_norm=args.clip_max_norm,
                lambda_det=float(active_lam_det),
                lambda_point=float(active_lam_point),
                use_amp=bool(use_amp),
                amp_dtype=str(args.amp_dtype),
                scaler=scaler,
            )

            lr_now = _get_optimizer_lr(optimizer)
            amp_scale_val = float(train_stats.get("amp_scale", 0.0)) if isinstance(train_stats, dict) else 0.0

            if isinstance(train_stats, dict):
                _csv_append(csv_log_path, [
                    epoch, "train",
                    f"{base_lam_det:.6f}", f"{base_lam_point:.6f}",
                    f"{active_lam_det:.6f}", f"{active_lam_point:.6f}",
                    lambda_schedule,
                    lr_now,
                    float(train_stats.get("loss", 0.0)),
                    float(train_stats.get("loss_point_raw", 0.0)),
                    float(train_stats.get("loss_det_raw", 0.0)),
                    float(train_stats.get("loss_point_cls", 0.0)),
                    float(train_stats.get("loss_point_reg", 0.0)),
                    float(train_stats.get("loss_objectness", 0.0)),
                    float(train_stats.get("loss_rpn_box_reg", 0.0)),
                    float(train_stats.get("loss_classifier", 0.0)),
                    float(train_stats.get("loss_box_reg", 0.0)),
                    amp_scale_val,
                ])

            common_state = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict() if scaler.is_enabled() else None,
                "epoch": epoch,
                "args": vars(args),
                "best_val_loss": best_val_loss,
                "base_lambda_det": float(base_lam_det),
                "base_lambda_point": float(base_lam_point),
                "active_lambda_det": float(active_lam_det),
                "active_lambda_point": float(active_lam_point),
                "lambda_schedule": lambda_schedule,
                "amp": bool(args.amp),
                "amp_dtype": str(args.amp_dtype),
            }

            save_checkpoint(common_state, out_dir / "last.pth")

            # single-only 구간 마지막 모델 저장
            if is_staged_single_run(args) and epoch == int(single_stage_final_epoch):
                save_checkpoint(common_state, out_dir / "single_stage_final.pth")
                print(f"[ckpt] saved single-stage final: {out_dir / 'single_stage_final.pth'}")

            # validation은 early stopping 시작 epoch 이후부터만 수행
            did_eval = should_run_validation(
                epoch=epoch,
                total_epochs=int(args.epochs),
                eval_freq=int(args.eval_freq),
                early_stopping_start_epoch=int(early_stopping_start_epoch),
            )

            if not did_eval:
                print(
                    f"[val-skip][epoch {epoch}] "
                    f"validation is disabled before early_stopping_start_epoch={early_stopping_start_epoch}"
                )
                continue

            val_stats = evaluate_crowd_no_overlap(
                model=model,
                criterion=criterion,
                data_loader=data_loader_val,
                device=device,
                lambda_det=float(active_lam_det),
                lambda_point=float(active_lam_point),
                use_amp=bool(use_amp),
                amp_dtype=str(args.amp_dtype),
                force_det_loss_display=bool(args.force_val_det_loss_display),
            )

            val_loss = float(val_stats.get("loss", 0.0))
            print(f"[val][epoch {epoch}] loss(weighted)={val_loss:.6f}  details={val_stats}")

            if isinstance(val_stats, dict):
                _csv_append(csv_log_path, [
                    epoch, "val",
                    f"{base_lam_det:.6f}", f"{base_lam_point:.6f}",
                    f"{active_lam_det:.6f}", f"{active_lam_point:.6f}",
                    lambda_schedule,
                    lr_now,
                    float(val_stats.get("loss", 0.0)),
                    float(val_stats.get("loss_point_raw", 0.0)),
                    float(val_stats.get("loss_det_raw", 0.0)),
                    float(val_stats.get("loss_point_cls", 0.0)),
                    float(val_stats.get("loss_point_reg", 0.0)),
                    float(val_stats.get("loss_objectness", 0.0)),
                    float(val_stats.get("loss_rpn_box_reg", 0.0)),
                    float(val_stats.get("loss_classifier", 0.0)),
                    float(val_stats.get("loss_box_reg", 0.0)),
                    0.0,
                ])

            improved = val_loss < (best_val_loss - float(args.early_stopping_min_delta))

            if improved:
                best_val_loss = val_loss
                no_improve_count = 0

                best_state = {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict() if scaler.is_enabled() else None,
                    "epoch": epoch,
                    "args": vars(args),
                    "best_val_loss": best_val_loss,
                    "base_lambda_det": float(base_lam_det),
                    "base_lambda_point": float(base_lam_point),
                    "active_lambda_det": float(active_lam_det),
                    "active_lambda_point": float(active_lam_point),
                    "lambda_schedule": lambda_schedule,
                    "amp": bool(args.amp),
                    "amp_dtype": str(args.amp_dtype),
                }
                save_checkpoint(best_state, out_dir / "best.pth")
                print(f"[ckpt] saved(best): {out_dir / 'best.pth'}")
            else:
                no_improve_count += 1
                print(f"[early_stop] no improvement ({no_improve_count}/{args.early_stopping_patience})")

                if no_improve_count >= int(args.early_stopping_patience):
                    print(f"[early_stop] triggered at epoch {epoch}")
                    break


if __name__ == "__main__":
    parser = argparse.ArgumentParser("P2PNet MultiTask Training", parents=[get_args_parser()], add_help=True)
    args = parser.parse_args()
    print(args)
    main(args)