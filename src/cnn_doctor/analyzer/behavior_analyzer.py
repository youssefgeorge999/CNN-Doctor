"""Read-only evaluation of a classifier's behavior on a DataLoader."""
from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader

CLASS_ACCURACY_GAP = 0.15        # class accuracy this far below overall accuracy is flagged
PREDICTION_RATIO_RANGE = (0.5, 1.5)  # predicted share / true share outside this range is flagged
OVERCONFIDENCE_GAP = 0.10        # mean confidence minus accuracy above this is flagged


@torch.no_grad()
def analyze_behavior(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module | None = None,
    device: torch.device | str | None = None,
) -> dict:
    """Evaluate loss, accuracy, per-class accuracy, prediction distribution and confidence.

    The model is run in eval mode without gradients; its weights are never changed and its
    original train/eval modes are restored afterwards. `criterion` defaults to CrossEntropyLoss
    and must use mean reduction.
    """
    if not isinstance(model, nn.Module):
        raise TypeError(f"model must be a torch.nn.Module, got {type(model).__name__}")
    criterion = nn.CrossEntropyLoss() if criterion is None else criterion
    device = device or next(model.parameters()).device

    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    total_loss, all_logits, all_labels = 0.0, [], []
    try:
        for batch in loader:
            if not isinstance(batch, (list, tuple)) or len(batch) != 2:
                raise ValueError("loader must yield (inputs, labels) batches")
            inputs, labels = batch
            logits = model(inputs.to(device))
            if logits.ndim != 2:
                raise ValueError(f"model must output logits of shape (batch, classes), got {tuple(logits.shape)}")
            if labels.min() < 0 or labels.max() >= logits.shape[1]:
                raise ValueError(f"labels must be in [0, {logits.shape[1] - 1}] to match the model output")
            total_loss += criterion(logits, labels.to(device)).item() * len(labels)
            all_logits.append(logits.cpu())
            all_labels.append(labels.cpu())
    finally:
        for module, mode in modes:
            module.training = mode
    if not all_logits:
        raise ValueError("loader produced no batches")

    logits, labels = torch.cat(all_logits), torch.cat(all_labels)
    num_classes = logits.shape[1]

    confidence, predictions = logits.softmax(dim=1).max(dim=1)
    correct = predictions == labels
    support = torch.bincount(labels, minlength=num_classes)
    predicted = torch.bincount(predictions, minlength=num_classes)
    hits = torch.bincount(labels[correct], minlength=num_classes)
    total = len(labels)
    accuracy = correct.double().mean().item()
    mean_confidence = confidence.nanmean().item()

    per_class = [{
        "class": c,
        "support": int(support[c]),
        "accuracy": hits[c].item() / support[c].item() if support[c] else None,
        "precision": hits[c].item() / predicted[c].item() if predicted[c] else None,
        "mean_confidence": confidence[predictions == c].nanmean().item() if predicted[c] else None,
    } for c in range(num_classes)]
    true_fraction = (support / total).tolist()
    predicted_fraction = (predicted / total).tolist()

    anomalies = []
    non_finite = int((~torch.isfinite(logits).all(dim=1)).sum())
    if non_finite:
        anomalies.append({"type": "non_finite_outputs", "location": "model output",
                          "message": f"{non_finite} of {total} samples produced NaN/Inf logits"})
    for entry in per_class:
        if entry["accuracy"] is not None and entry["accuracy"] < accuracy - CLASS_ACCURACY_GAP:
            anomalies.append({"type": "low_class_accuracy", "location": f"class {entry['class']}",
                              "message": f"accuracy {entry['accuracy']:.3f} vs overall {accuracy:.3f}"})
    for c in range(num_classes):
        if true_fraction[c] == 0:
            continue
        ratio = predicted_fraction[c] / true_fraction[c]
        if not PREDICTION_RATIO_RANGE[0] <= ratio <= PREDICTION_RATIO_RANGE[1]:
            kind = "over_predicted_class" if ratio > 1 else "under_predicted_class"
            anomalies.append({"type": kind, "location": f"class {c}",
                              "message": f"predicted {predicted_fraction[c]:.3f} of samples but {true_fraction[c]:.3f} are true"})
    if mean_confidence - accuracy > OVERCONFIDENCE_GAP:
        anomalies.append({"type": "overconfidence", "location": "model output",
                          "message": f"mean confidence {mean_confidence:.3f} exceeds accuracy {accuracy:.3f}"})

    return {
        "num_samples": total,
        "num_classes": num_classes,
        "loss": total_loss / total,
        "accuracy": accuracy,
        "mean_confidence": mean_confidence,
        "mean_confidence_correct": confidence[correct].nanmean().item() if correct.any() else None,
        "mean_confidence_incorrect": confidence[~correct].nanmean().item() if not correct.all() else None,
        "per_class": per_class,
        "prediction_distribution": {
            "true_fraction": true_fraction,
            "predicted_fraction": predicted_fraction,
        },
        "anomalies": anomalies,
    }
