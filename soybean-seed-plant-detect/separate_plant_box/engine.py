# engine.py
import torch
import util.misc as utils
from torch.cuda.amp import autocast


def _to_nested_tensor(samples, device):
    if isinstance(samples, utils.NestedTensor):
        return samples.to(device)

    if isinstance(samples, (list, tuple)):
        samples = utils.nested_tensor_from_tensor_list(
            [s.to(device) for s in samples]
        )
        return samples

    if torch.is_tensor(samples):
        return samples.to(device)

    raise TypeError(f"Unsupported samples type: {type(samples)}")


def _move_targets_to_device(targets, device):
    out = []
    for t in targets:
        if t is None:
            out.append(t)
            continue
        td = {}
        for k, v in t.items():
            if torch.is_tensor(v):
                td[k] = v.to(device)
            else:
                td[k] = v
        out.append(td)
    return out


def _sum_loss_dict(loss_dict):
    total = None
    for v in loss_dict.values():
        if v is None:
            continue
        if not torch.is_tensor(v):
            v = torch.tensor(float(v))
        total = v if total is None else total + v

    if total is None:
        total = torch.tensor(0.0)
    return total


def train_one_epoch(
    model,
    criterion,
    data_loader,
    optimizer,
    device,
    epoch,
    scaler,
    max_norm=0.0,
    print_freq=10,
):
    model.train()

    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter("lr", utils.SmoothedValue(window_size=1, fmt="{value:.6f}"))
    header = f"Epoch: [{epoch}]"

    for samples, targets_det in metric_logger.log_every(data_loader, print_freq, header):
        samples = _to_nested_tensor(samples, device)
        targets_det = _move_targets_to_device(targets_det, device)

        optimizer.zero_grad(set_to_none=True)

        # ======================
        # AMP forward
        # ======================
        with autocast():
            loss_dict = model(samples, targets_det=targets_det)

            if not isinstance(loss_dict, dict):
                raise TypeError(
                    "Model must return dict of losses. "
                    f"Got {type(loss_dict)}"
                )

            losses = _sum_loss_dict(loss_dict)

        if not torch.isfinite(losses):
            raise FloatingPointError(
                f"Loss is not finite: {losses.item()} | loss_dict={loss_dict}"
            )

        # ======================
        # AMP backward
        # ======================
        scaler.scale(losses).backward()

        if max_norm and max_norm > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)

        scaler.step(optimizer)
        scaler.update()

        # logging
        loss_dict_detached = {
            k: float(v.detach().item())
            for k, v in loss_dict.items()
            if v is not None
        }

        metric_logger.update(loss=float(losses.detach().item()), **loss_dict_detached)
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

    metric_logger.synchronize_between_processes()
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate_det_loss(
    model,
    data_loader,
    device,
    print_freq=50,
):
    was_training = model.training
    model.train()

    metric_logger = utils.MetricLogger(delimiter="  ")
    header = "Val:"

    for samples, targets_det in metric_logger.log_every(data_loader, print_freq, header):
        samples = _to_nested_tensor(samples, device)
        targets_det = _move_targets_to_device(targets_det, device)

        # AMP validation forward
        with autocast():
            loss_dict = model(samples, targets_det=targets_det)
            losses = _sum_loss_dict(loss_dict)

        loss_dict_detached = {
            k: float(v.detach().item())
            for k, v in loss_dict.items()
            if v is not None
        }

        metric_logger.update(loss=float(losses.detach().item()), **loss_dict_detached)

    metric_logger.synchronize_between_processes()

    if not was_training:
        model.eval()

    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}
