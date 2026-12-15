"""Combine the weight and behavior analyses into one JSON-serializable diagnostic report."""
from __future__ import annotations

import math
from typing import Any

from torch import nn
from torch.utils.data import DataLoader

from .behavior_analyzer import analyze_behavior
from .weight_analyzer import analyze_weights


def round_floats(value: Any, digits: int = 4) -> Any:
    """Round floats recursively and replace NaN/Inf with None so the result is strict JSON."""
    if isinstance(value, float):
        return round(value, digits) if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: round_floats(item, digits) for key, item in value.items()}
    if isinstance(value, list):
        return [round_floats(item, digits) for item in value]
    return value


def generate_report(
    model: nn.Module,
    loader: DataLoader,
    model_name: str | None = None,
    criterion: nn.Module | None = None,
    device: str | None = None,
) -> dict:
    """Run both analyzers and return a report that `json.dumps` accepts.

    Layout: model_info, weights (overall / layers / output_layer_rows), behavior,
    warnings (merged anomalies of both analyzers) and errors (analyzers that failed).
    """
    if not isinstance(model, nn.Module):
        raise TypeError(f"model must be a torch.nn.Module, got {type(model).__name__}")

    report = {
        "model_info": {
            "name": model_name or type(model).__name__,
            "class": type(model).__name__,
            "num_parameters": sum(p.numel() for p in model.parameters()),
            "num_trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "layers": [
                {"name": name, "type": type(module).__name__}
                for name, module in model.named_modules()
                if name and not list(module.children())
            ],
        },
        "weights": None,
        "behavior": None,
        "warnings": [],
        "errors": [],
    }
    analyses = {"weights": lambda: analyze_weights(model),
                "behavior": lambda: analyze_behavior(model, loader, criterion, device)}
    for section, analyze in analyses.items():
        try:
            result = analyze()
        except (TypeError, ValueError, RuntimeError) as error:
            report["errors"].append(f"{section}: {error}")
            continue
        report["warnings"] += [{"source": section, **anomaly} for anomaly in result.pop("anomalies")]
        report[section] = result
    return round_floats(report)
