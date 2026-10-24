# engine.py
from typing import Optional

import torch
from torch.cuda.amp import autocast, GradScaler

import util.misc as utils


def _to_nested_tensor(samples, device):
    if isinstance(samples, utils.NestedTensor):
        return samples.to(device)

    if isinstance(samples, (list, tuple)):
        samples = utils.nested_tensor_from_tensor_list([s.to(device) for s in samples])
        return samples

    if torch.is_tensor(samples):
        samples = samples.to(device)
        b, c, h, w = samples.shape
        mask = torch.zeros((b, h, w), dtype=torch.bool, device=device)
        return utils.NestedTensor(samples, mask)

    raise TypeError(f"Unsupported samples type: {type(samples)}")


def _move_to_device_recursive(obj, device):
    if obj is None:
        return None
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: _move_to_device_recursive(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        out_list = [_move_to_device_recursive(x, device) for x in obj]
        return type(obj)(out_list)
    return obj


def _targets_point_to_targets_det(targets_point):
    if targets_point is None:
        return None
    if not isinstance(targets_point, (list, tuple)):
        return None
    if len(targets_point) == 0:
        return []

    out = []
    for t in targets_point:
        if not isinstance(t, dict):
            out.append({
                "boxes": torch.zeros((0, 4)),
                "labels": torch.zeros((0,), dtype=torch.int64),
            })
            continue

        boxes = t.get("boxes", None)
        if boxes is None:
            boxes = torch.zeros((0, 4))

        labels = t.get("labels_det", None)
        if labels is None:
            labels = torch.ones((boxes.shape[0],), dtype=torch.int64)

        out.append({"boxes": boxes, "labels": labels})
    return out


def _parse_batch(batch):
    if isinstance(batch, (list, tuple)) and len(batch) == 2:
        samples, targets = batch

        if isinstance(targets, (list, tuple)) and len(targets) > 0 and isinstance(targets[0], dict):
            targets_point = list(targets)
            targets_det = _targets_point_to_targets_det(targets_point)
            return samples, targets_point, targets_det

        if isinstance(targets, (list, tuple)) and len(targets) == 2:
            targets_point, targets_det = targets[0], targets[1]
            return samples, targets_point, targets_det

        if isinstance(targets, dict):
            targets_point = targets.get("targets_point", targets.get("point", targets))
            targets_det = targets.get("targets_det", targets.get("det", None))
            return samples, targets_point, targets_det

        return samples, targets, None

    if isinstance(batch, (list, tuple)) and len(batch) == 3:
        samples, targets_point, targets_det = batch
        return samples, targets_point, targets_det

    raise TypeError(
        f"Unsupported batch format: type={type(batch)}, "
        f"len={len(batch) if isinstance(batch, (list, tuple)) else 'NA'}"
    )


def _unpack_model_output(model_out, training: bool):
    det_out = None
    det_losses = {}

    if isinstance(model_out, (tuple, list)):
        if len(model_out) == 2:
            outputs_point = model_out[0]
            second = model_out[1]
            if training:
                det_losses = second if isinstance(second, dict) else {}
            else:
                det_out = second
            return outputs_point, det_losses, det_out

        raise ValueError(f"Unsupported model tuple output: len={len(model_out)}")

    if isinstance(model_out, dict):
        outputs_point = model_out.get("point", model_out)
        det_out = model_out.get("det", None)
        det_losses = model_out.get("det_losses", {}) or {}
        return outputs_point, det_losses, det_out

    raise ValueError(f"Unsupported model output type: {type(model_out)}")


def _sum_losses(loss_dict, device):
    total = torch.tensor(0.0, device=device)
    if not isinstance(loss_dict, dict):
        return total
    for v in loss_dict.values():
        if v is None:
            continue
        if not torch.is_tensor(v):
            v = torch.tensor(float(v), device=device)
        total = total + v
    return total


def _aggregate_det_losses(loss_dict, device):
    keys = ["loss_objectness", "loss_rpn_box_reg", "loss_classifier", "loss_box_reg"]
    out = {}
    for k in keys:
        v = loss_dict.get(k, None)
        if v is None:
            out[k] = torch.tensor(0.0, device=device)
        else:
            out[k] = v if torch.is_tensor(v) else torch.tensor(float(v), device=device)
    return out


def train_one_epoch(
    model,
    criterion,
    data_loader,
    optimizer,
    device,
    epoch,
    max_norm=0.0,
    lambda_det=1.0,
    lambda_point=1.0,
    print_freq=10,
    use_amp: bool = True,
    scaler: Optional[GradScaler] = None,
):
    model.train()
    criterion.train()

    amp_enabled = bool(use_amp) and (device.type == "cuda") and torch.cuda.is_available()
    if scaler is None:
        scaler = GradScaler(enabled=amp_enabled)

    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter("lr", utils.SmoothedValue(window_size=1, fmt="{value:.6f}"))
    header = f"Epoch: [{epoch}]"

    for batch in metric_logger.log_every(data_loader, print_freq, header):
        samples, targets_point, targets_det = _parse_batch(batch)

        samples = _to_nested_tensor(samples, device)
        targets_point = _move_to_device_recursive(targets_point, device)
        targets_det = _move_to_device_recursive(targets_det, device)

        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=amp_enabled):
            model_out = model(samples, targets_point=targets_point, targets_det=targets_det)
            outputs_point, det_losses, _ = _unpack_model_output(model_out, training=True)

            point_loss_dict = criterion(outputs_point, targets_point)
            point_loss = _sum_losses(point_loss_dict, device=device)

            det_loss_dict_raw = {}
            for k, v in (det_losses or {}).items():
                if v is None:
                    continue
                det_loss_dict_raw[k] = v if torch.is_tensor(v) else torch.tensor(float(v), device=device)

            det_loss_dict = _aggregate_det_losses(det_loss_dict_raw, device=device)
            det_loss = _sum_losses(det_loss_dict, device=device)

            total_loss = (float(lambda_point) * point_loss) + (float(lambda_det) * det_loss)

        if amp_enabled:
            scaler.scale(total_loss).backward()
            if max_norm and max_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            total_loss.backward()
            if max_norm and max_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            optimizer.step()

        metric_logger.update(loss=float(total_loss.detach().item()))
        metric_logger.update(loss_point_raw=float(point_loss.detach().item()))
        metric_logger.update(loss_det_raw=float(det_loss.detach().item()))

        for k, v in point_loss_dict.items():
            metric_logger.update(**{k: v.item() if torch.is_tensor(v) else float(v)})

        for k, v in det_loss_dict.items():
            metric_logger.update(**{k: v.item() if torch.is_tensor(v) else float(v)})

        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate_multitask(
    model,
    criterion,
    data_loader,
    device,
    lambda_det=1.0,
    lambda_point=1.0,
    print_freq=50,
    use_amp: bool = True,
):
    model.eval()
    criterion.eval()

    amp_enabled = bool(use_amp) and (device.type == "cuda") and torch.cuda.is_available()

    metric_logger = utils.MetricLogger(delimiter="  ")
    header = "Val:"

    for batch in metric_logger.log_every(data_loader, print_freq, header):
        samples, targets_point, targets_det = _parse_batch(batch)

        samples = _to_nested_tensor(samples, device)
        targets_point = _move_to_device_recursive(targets_point, device)
        targets_det = _move_to_device_recursive(targets_det, device)

        with autocast(enabled=amp_enabled):
            # detection loss를 얻기 위해 잠깐 train 모드 forward를 사용
            model.train()
            model_out = model(samples, targets_point=targets_point, targets_det=targets_det)
            outputs_point, det_losses, _ = _unpack_model_output(model_out, training=True)
            model.eval()

            point_loss_dict = criterion(outputs_point, targets_point)
            point_loss = _sum_losses(point_loss_dict, device=device)

            det_loss_dict_raw = {}
            for k, v in (det_losses or {}).items():
                if v is None:
                    continue
                det_loss_dict_raw[k] = v if torch.is_tensor(v) else torch.tensor(float(v), device=device)

            # validation에서도 box/object 관련 loss를 명시적으로 기록
            det_loss_dict = _aggregate_det_losses(det_loss_dict_raw, device=device)
            det_loss = _sum_losses(det_loss_dict, device=device)

            total_loss = (float(lambda_point) * point_loss) + (float(lambda_det) * det_loss)

        metric_logger.update(loss=float(total_loss.detach().item()))
        metric_logger.update(loss_point_raw=float(point_loss.detach().item()))
        metric_logger.update(loss_det_raw=float(det_loss.detach().item()))

        for k, v in point_loss_dict.items():
            metric_logger.update(**{k: v.item() if torch.is_tensor(v) else float(v)})

        for k, v in det_loss_dict.items():
            metric_logger.update(**{k: v.item() if torch.is_tensor(v) else float(v)})

    metric_logger.synchronize_between_processes()
    print("Validation stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}