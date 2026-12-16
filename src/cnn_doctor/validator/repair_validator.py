"""Validation metrics comparing corrupted vs. repaired (and optionally healthy) models."""
import torch
from torch import nn
from torch.utils.data import DataLoader

from cnn_doctor.analyzer import analyze_behavior, analyze_weights


@torch.no_grad()
def _weight_distance(model_a: nn.Module, model_b: nn.Module) -> float:
    state_a, state_b = model_a.state_dict(), model_b.state_dict()
    sq_sum = 0.0
    for k, ta in state_a.items():
        if ta.is_floating_point() and k in state_b:
            diff = ta.detach().cpu().double() - state_b[k].detach().cpu().double()
            sq_sum += float((diff * diff).sum())
    return sq_sum ** 0.5


def validate_repair(
    corrupted_model: nn.Module,
    repaired_model: nn.Module,
    loader: DataLoader,
    healthy_model: nn.Module | None = None,
) -> dict:
    before_beh = analyze_behavior(corrupted_model, loader)
    after_beh = analyze_behavior(repaired_model, loader)
    after_weights = analyze_weights(repaired_model)

    acc_before, acc_after = before_beh["accuracy"], after_beh["accuracy"]
    acc_gain = acc_after - acc_before

    result = {
        "accuracy_before": round(acc_before, 4),
        "accuracy_after": round(acc_after, 4),
        "accuracy_gain": round(acc_gain, 4),
        "loss_before": round(before_beh["loss"], 4),
        "loss_after": round(after_beh["loss"], 4),
        "remaining_weight_warnings": after_weights["anomalies"],
        "remaining_behavior_warnings": after_beh["anomalies"],
        "repair_succeeded": acc_gain > 0.01,
    }

    if healthy_model is not None:
        healthy_acc = analyze_behavior(healthy_model, loader)["accuracy"]
        dropped = healthy_acc - acc_before
        acc_recovery = (acc_gain / dropped) if dropped > 1e-6 else 1.0
        dist_before = _weight_distance(corrupted_model, healthy_model)
        dist_after = _weight_distance(repaired_model, healthy_model)
        weight_recovery = (1.0 - dist_after / dist_before) if dist_before > 1e-9 else 1.0

        result.update({
            "healthy_accuracy": round(healthy_acc, 4),
            "accuracy_recovery_ratio": round(acc_recovery, 4),
            "weight_l2_dist_before": round(dist_before, 4),
            "weight_l2_dist_after": round(dist_after, 4),
            "weight_recovery_ratio": round(weight_recovery, 4),
        })

    return result
