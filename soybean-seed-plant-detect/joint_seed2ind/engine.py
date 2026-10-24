# engine.py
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
        out = [_move_to_device_recursive(x, device) for x in obj]
        return type(obj)(out)
    return obj


def _targets_point_to_targets_det(targets_point):
    if targets_point is None:
        return None
    if not isinstance(targets_point, (list, tuple)):
        return None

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

        out.append({
            "boxes": boxes,
            "labels": labels,
        })
    return out


def _parse_batch(batch):
    """
    return:
        samples, targets_point, targets_det
    """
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
    """
    train:
        (outputs_point, det_losses)
        or
        (outputs_point, det_out, det_losses)

    eval:
        (outputs_point, det_out)
        or
        (outputs_point, det_out, det_losses)
        or
        dict

    return:
        outputs_point, det_losses, det_out
    """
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
    if not isinstance(loss_dict, dict):
        return total
    for v in loss_dict.values():
        if v is None:
            continue
        if torch.is_tensor(v):
            total = total + v
        else:
            total = total + torch.tensor(float(v), device=device)
    return total


def _aggregate_det_losses(det_loss_dict, device):
    """
    canonical keys:
      loss_objectness, loss_rpn_box_reg, loss_classifier, loss_box_reg
    """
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
def _compute_det_losses_for_display(model, samples, targets_point, targets_det, use_amp=True):
    was_training = model.training

    model.train()
    _freeze_batchnorm_eval(model)

    with autocast(enabled=use_amp):
        model_out2 = model(samples, targets_point=targets_point, targets_det=targets_det)
        _, det_losses2, _ = _unpack_model_output(model_out2, training=True)

    if not was_training:
        model.eval()

    if isinstance(det_losses2, dict):
        return det_losses2
    return {}


def _count_det_loss_terms(det_loss_dict):
    if not isinstance(det_loss_dict, dict):
        return 0
    cnt = 0
    for v in det_loss_dict.values():
        if v is None:
            continue
        cnt += 1
    return cnt


def train_one_epoch(
    model,
    criterion,
    data_loader,
    optimizer,
    device,
    epoch,
    max_norm=0,
    lambda_det=1.0,
    lambda_point=1.0,
    print_freq=10,
    use_amp=True,
    amp_dtype="fp16",
    scaler=None,
):
    model.train()
    criterion.train()

    if scaler is None:
        use_scaler = bool(use_amp) and (str(amp_dtype).lower() == "fp16")
        scaler = GradScaler(enabled=use_scaler)

    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter("lr", utils.SmoothedValue(window_size=1, fmt="{value:.6f}"))
    header = f"Epoch: [{epoch}]"

    for batch in metric_logger.log_every(data_loader, print_freq, header):
        samples, targets_point, targets_det = _parse_batch(batch)

        samples = _to_nested_tensor(samples, device)
        targets_point = _move_to_device_recursive(targets_point, device)
        targets_det = _move_to_device_recursive(targets_det, device)

        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=use_amp):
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

            loss = (float(lambda_point) * point_loss) + (float(lambda_det) * det_loss)

        if scaler.is_enabled():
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
        metric_logger.update(loss_point_raw=float(point_loss.detach().item()))
        metric_logger.update(loss_det_raw=float(det_loss.detach().item()))

        for k, v in point_loss_dict.items():
            metric_logger.update(**{k: v.item() if torch.is_tensor(v) else float(v)})

        for k, v in det_loss_dict.items():
            metric_logger.update(**{k: v.item() if torch.is_tensor(v) else float(v)})

        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

        if scaler.is_enabled():
            metric_logger.update(amp_scale=float(scaler.get_scale()))
        else:
            metric_logger.update(amp_scale=0.0)

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate_crowd_no_overlap(
    model,
    criterion,
    data_loader,
    device,
    lambda_det=1.0,
    lambda_point=1.0,
    print_freq=10,
    force_det_loss_display=False,
    use_amp=True,
    amp_dtype="fp16",
):
    model.eval()
    criterion.eval()

    metric_logger = utils.MetricLogger(delimiter="  ")
    header = "Test:"

    for batch in metric_logger.log_every(data_loader, print_freq, header):
        samples, targets_point, targets_det = _parse_batch(batch)

        samples = _to_nested_tensor(samples, device)
        targets_point = _move_to_device_recursive(targets_point, device)
        targets_det = _move_to_device_recursive(targets_det, device)

        with autocast(enabled=use_amp):
            model_out = model(samples, targets_point=targets_point, targets_det=targets_det)
            outputs_point, det_losses, _ = _unpack_model_output(model_out, training=False)

            point_loss_dict = criterion(outputs_point, targets_point)
            point_loss = _sum_losses(point_loss_dict, device=device)

        det_loss_dict = {}
        if isinstance(det_losses, dict):
            for k, v in det_losses.items():
                if v is None:
                    continue
                det_loss_dict[k] = v if torch.is_tensor(v) else torch.tensor(float(v), device=device)

        need_extra_forward = (_count_det_loss_terms(det_loss_dict) == 0)

        if need_extra_forward:
            det_losses2 = _compute_det_losses_for_display(
                model=model,
                samples=samples,
                targets_point=targets_point,
                targets_det=targets_det,
                use_amp=use_amp,
            )
            if isinstance(det_losses2, dict) and len(det_losses2) > 0:
                det_loss_dict = {}
                for k, v in det_losses2.items():
                    if v is None:
                        continue
                    det_loss_dict[k] = v if torch.is_tensor(v) else torch.tensor(float(v), device=device)

        det_loss = torch.tensor(0.0, device=device)
        for v in det_loss_dict.values():
            det_loss = det_loss + (v if torch.is_tensor(v) else torch.tensor(float(v), device=device))
        det_loss_dict = _aggregate_det_losses(det_loss_dict, device=device)

        total = (float(lambda_point) * point_loss) + (float(lambda_det) * det_loss)

        metric_logger.update(loss=float(total.detach().item()))
        metric_logger.update(loss_point_raw=float(point_loss.detach().item()))
        metric_logger.update(loss_det_raw=float(det_loss.detach().item()))

        for k, v in point_loss_dict.items():
            metric_logger.update(**{k: v.item() if torch.is_tensor(v) else float(v)})

        for k, v in det_loss_dict.items():
            metric_logger.update(**{k: v.item() if torch.is_tensor(v) else float(v)})

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}