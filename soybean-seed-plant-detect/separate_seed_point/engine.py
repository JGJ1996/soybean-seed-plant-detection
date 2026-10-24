# engine.py
import torch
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


def _parse_batch(batch):
    if isinstance(batch, (list, tuple)) and len(batch) == 2:
        samples, targets = batch
        return samples, targets
    raise TypeError(f"Unsupported batch format: {type(batch)}")


def _sum_losses(loss_dict, device):
    total = torch.tensor(0.0, device=device)
    for v in loss_dict.values():
        if v is None:
            continue
        total = total + (v if torch.is_tensor(v) else torch.tensor(float(v), device=device))
    return total


# 🔥 AMP 적용
def train_one_epoch(
    model,
    criterion,
    data_loader,
    optimizer,
    device,
    epoch,
    max_norm=0,
    print_freq=10,
):
    model.train()
    criterion.train()

    scaler = torch.cuda.amp.GradScaler()

    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter("lr", utils.SmoothedValue(window_size=1, fmt="{value:.6f}"))
    header = f"Epoch: [{epoch}]"

    for batch in metric_logger.log_every(data_loader, print_freq, header):
        samples, targets = _parse_batch(batch)

        samples = _to_nested_tensor(samples, device)
        targets = _move_to_device_recursive(targets, device)

        optimizer.zero_grad(set_to_none=True)

        # 🔥 autocast
        with torch.cuda.amp.autocast():
            outputs = model(samples)
            loss_dict = criterion(outputs, targets)
            loss = _sum_losses(loss_dict, device=device)

        # 🔥 scaler backward
        scaler.scale(loss).backward()

        if max_norm and max_norm > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)

        scaler.step(optimizer)
        scaler.update()

        metric_logger.update(loss=float(loss.detach().item()))
        for k, v in loss_dict.items():
            metric_logger.update(**{k: v.item() if torch.is_tensor(v) else float(v)})
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate_crowd_no_overlap(
    model,
    criterion,
    data_loader,
    device,
    print_freq=10,
):
    model.eval()
    criterion.eval()

    metric_logger = utils.MetricLogger(delimiter="  ")
    header = "Test:"

    for batch in metric_logger.log_every(data_loader, print_freq, header):
        samples, targets = _parse_batch(batch)

        samples = _to_nested_tensor(samples, device)
        targets = _move_to_device_recursive(targets, device)

        # 🔥 eval도 autocast
        with torch.cuda.amp.autocast():
            outputs = model(samples)
            loss_dict = criterion(outputs, targets)
            loss = _sum_losses(loss_dict, device=device)

        metric_logger.update(loss=float(loss.detach().item()))
        for k, v in loss_dict.items():
            metric_logger.update(**{k: v.item() if torch.is_tensor(v) else float(v)})

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}
