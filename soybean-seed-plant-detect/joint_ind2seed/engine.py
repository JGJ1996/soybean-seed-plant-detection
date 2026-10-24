import math
import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
import util.misc as utils
from typing import Optional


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
            out.append({"boxes": torch.zeros((0, 4)), "labels": torch.zeros((0,), dtype=torch.int64)})
            continue

        boxes = t.get("boxes", None)
        if boxes is None:
            boxes = torch.zeros((0, 4))

        labels = t.get("labels_det", None)
        if labels is None:
            labels = torch.zeros((boxes.shape[0],), dtype=torch.int64)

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
        f"Unsupported batch format: type={type(batch)}, len={len(batch) if isinstance(batch,(list,tuple)) else 'NA'}"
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

        if len(model_out) == 3:
            outputs_point = model_out[0]
            det_out = model_out[1]
            det_losses = model_out[2] if isinstance(model_out[2], dict) else {}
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
    for v in loss_dict.values():
        if v is None:
            continue
        total = total + (v if torch.is_tensor(v) else torch.tensor(float(v), device=device))
    return total


def _aggregate_det_losses(det_loss_dict, device):
    def _get(k):
        v = det_loss_dict.get(k, None)
        if v is None:
            return torch.tensor(0.0, device=device)
        return v if torch.is_tensor(v) else torch.tensor(float(v), device=device)

    loss_objectness = _get("loss_objectness")
    loss_rpn_box_reg = _get("loss_rpn_box_reg")
    loss_classifier = _get("loss_classifier")
    loss_box_reg = _get("loss_box_reg")

    for k, v in det_loss_dict.items():
        if v is None:
            continue
        tv = v if torch.is_tensor(v) else torch.tensor(float(v), device=device)
        if k.endswith("loss_classifier") and k != "loss_classifier":
            loss_classifier = loss_classifier + tv
        if k.endswith("loss_box_reg") and k != "loss_box_reg":
            loss_box_reg = loss_box_reg + tv

    det_loss_dict["loss_objectness"] = loss_objectness
    det_loss_dict["loss_rpn_box_reg"] = loss_rpn_box_reg
    det_loss_dict["loss_classifier"] = loss_classifier
    det_loss_dict["loss_box_reg"] = loss_box_reg
    return det_loss_dict


def _freeze_batchnorm_eval(module: torch.nn.Module):
    for m in module.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.eval()


@torch.no_grad()
def _compute_det_losses_for_display(model, samples, targets_point, targets_det, use_amp=False):
    was_training = model.training

    model.train()
    _freeze_batchnorm_eval(model)

    with autocast(enabled=bool(use_amp)):
        model_out2 = model(samples, targets_point=targets_point, targets_det=targets_det)

    _, det_losses2, _ = _unpack_model_output(model_out2, training=True)

    if not was_training:
        model.eval()

    if isinstance(det_losses2, dict):
        return det_losses2
    return {}


def compute_loss_weights(
    epoch: int,
    schedule_mode: str = "point_first",
    single_phase_epochs: int = 10,
    ramp_epochs: int = 10,
):
    """
    schedule_mode:
      - point_first:
          0~9   : point=1, det=0
          10~19 : point=1, det=cosine ramp 0->1
          20~   : point=1, det=1
      - box_first:
          0~9   : point=0, det=1
          10~19 : point=cosine ramp 0->1, det=1
          20~   : point=1, det=1
      - joint:
          all   : point=1, det=1
    """
    mode = str(schedule_mode).lower()

    if mode == "joint":
        return 1.0, 1.0

    if epoch < int(single_phase_epochs):
        if mode == "point_first":
            return 1.0, 0.0
        if mode == "box_first":
            return 0.0, 1.0
        raise ValueError(f"Unknown schedule_mode: {schedule_mode}")

    if epoch < int(single_phase_epochs + ramp_epochs):
        progress = float(epoch - single_phase_epochs + 1) / float(ramp_epochs)
        progress = max(0.0, min(1.0, progress))
        ramp = 0.5 * (1.0 - math.cos(math.pi * progress))

        if mode == "point_first":
            return 1.0, ramp
        if mode == "box_first":
            return ramp, 1.0
        raise ValueError(f"Unknown schedule_mode: {schedule_mode}")

    if mode == "point_first":
        return 1.0, 1.0
    if mode == "box_first":
        return 1.0, 1.0

    raise ValueError(f"Unknown schedule_mode: {schedule_mode}")


def train_one_epoch(
    model,
    criterion,
    data_loader,
    optimizer,
    device,
    epoch,
    max_norm=0,
    print_freq=10,
    use_amp: bool = True,
    scaler: Optional[GradScaler] = None,
    schedule_mode: str = "point_first",
    single_phase_epochs: int = 10,
    ramp_epochs: int = 10,
):
    model.train()
    criterion.train()

    lambda_point, lambda_det = compute_loss_weights(
        epoch=epoch,
        schedule_mode=schedule_mode,
        single_phase_epochs=single_phase_epochs,
        ramp_epochs=ramp_epochs,
    )

    amp_enabled = bool(use_amp) and (device is not None) and (str(device).startswith("cuda")) and torch.cuda.is_available()
    if scaler is None:
        scaler = GradScaler(enabled=amp_enabled)

    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter("lr", utils.SmoothedValue(window_size=1, fmt="{value:.6f}"))
    metric_logger.add_meter("lambda_point", utils.SmoothedValue(window_size=1, fmt="{value:.4f}"))
    metric_logger.add_meter("lambda_det", utils.SmoothedValue(window_size=1, fmt="{value:.4f}"))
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

            det_loss_dict = {}
            det_loss = torch.tensor(0.0, device=device)
            if isinstance(det_losses, dict):
                for k, v in det_losses.items():
                    if v is None:
                        continue
                    tv = v if torch.is_tensor(v) else torch.tensor(float(v), device=device)
                    det_loss_dict[k] = tv
                    det_loss = det_loss + tv
            det_loss_dict = _aggregate_det_losses(det_loss_dict, device=device)

            raw_point_loss = point_loss.detach()
            raw_det_loss = det_loss.detach()

            loss = (float(lambda_point) * point_loss) + (float(lambda_det) * det_loss)

        if amp_enabled:
            scaler.scale(loss).backward()
            if max_norm and max_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if max_norm and max_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            optimizer.step()

        metric_logger.update(loss=float(loss.detach().item()))
        metric_logger.update(loss_point_raw=float(raw_point_loss.item()))
        metric_logger.update(loss_det_raw=float(raw_det_loss.item()))
        metric_logger.update(lambda_point=float(lambda_point))
        metric_logger.update(lambda_det=float(lambda_det))

        for k, v in point_loss_dict.items():
            metric_logger.update(**{k: v.item() if torch.is_tensor(v) else float(v)})

        for k, v in det_loss_dict.items():
            metric_logger.update(**{k: v.item() if torch.is_tensor(v) else float(v)})

        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    stats["lambda_point"] = float(lambda_point)
    stats["lambda_det"] = float(lambda_det)
    return stats


@torch.no_grad()
def evaluate_crowd_no_overlap(
    model,
    criterion,
    data_loader,
    device,
    print_freq=10,
    force_det_loss_display=False,
    use_amp: bool = True,
    schedule_mode: str = "point_first",
    single_phase_epochs: int = 10,
    ramp_epochs: int = 10,
    epoch: int = 0,
):
    """
    Validation loss는 inference path가 아니라
    'train-style forward (BN frozen)'로 계산해야 0으로 붕 뜨지 않는다.
    """
    model.eval()
    criterion.eval()

    lambda_point, lambda_det = compute_loss_weights(
        epoch=epoch,
        schedule_mode=schedule_mode,
        single_phase_epochs=single_phase_epochs,
        ramp_epochs=ramp_epochs,
    )

    amp_enabled = bool(use_amp) and (device is not None) and (str(device).startswith("cuda")) and torch.cuda.is_available()

    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter("lambda_point", utils.SmoothedValue(window_size=1, fmt="{value:.4f}"))
    metric_logger.add_meter("lambda_det", utils.SmoothedValue(window_size=1, fmt="{value:.4f}"))
    header = "Test:"

    for batch in metric_logger.log_every(data_loader, print_freq, header):
        samples, targets_point, targets_det = _parse_batch(batch)

        samples = _to_nested_tensor(samples, device)
        targets_point = _move_to_device_recursive(targets_point, device)
        targets_det = _move_to_device_recursive(targets_det, device)

        # ------------------------------------------
        # 핵심: validation도 train-style loss path 사용
        # ------------------------------------------
        was_training = model.training
        model.train()
        _freeze_batchnorm_eval(model)

        with autocast(enabled=amp_enabled):
            model_out = model(samples, targets_point=targets_point, targets_det=targets_det)
            outputs_point, det_losses, _ = _unpack_model_output(model_out, training=True)

            point_loss_dict = criterion(outputs_point, targets_point)
            point_loss = _sum_losses(point_loss_dict, device=device)

        if not was_training:
            model.eval()

        det_loss_dict = {}
        det_loss = torch.tensor(0.0, device=device)

        if isinstance(det_losses, dict):
            for k, v in det_losses.items():
                if v is None:
                    continue
                tv = v if torch.is_tensor(v) else torch.tensor(float(v), device=device)
                det_loss_dict[k] = tv
                det_loss = det_loss + tv

        det_loss_dict = _aggregate_det_losses(det_loss_dict, device=device)

        raw_point_loss = point_loss.detach()
        raw_det_loss = det_loss.detach()

        loss = (float(lambda_point) * point_loss) + (float(lambda_det) * det_loss)

        metric_logger.update(loss=float(loss.item()))
        metric_logger.update(loss_point_raw=float(raw_point_loss.item()))
        metric_logger.update(loss_det_raw=float(raw_det_loss.item()))
        metric_logger.update(lambda_point=float(lambda_point))
        metric_logger.update(lambda_det=float(lambda_det))

        for k, v in point_loss_dict.items():
            metric_logger.update(**{k: v.item() if torch.is_tensor(v) else float(v)})

        for k, v in det_loss_dict.items():
            metric_logger.update(**{k: v.item() if torch.is_tensor(v) else float(v)})

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)

    stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    stats["lambda_point"] = float(lambda_point)
    stats["lambda_det"] = float(lambda_det)
    return stats