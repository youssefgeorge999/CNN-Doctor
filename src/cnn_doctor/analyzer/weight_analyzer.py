"""Read-only, layer-by-layer statistics of a PyTorch model's weights."""
from __future__ import annotations

import torch
from torch import nn

HIGH_ZERO_PERCENT = 50.0
ROW_OUTLIER_Z = 3.5


def tensor_stats(tensor: torch.Tensor) -> dict:
    """Summary statistics of one tensor. Mean/std/min/max/norms ignore NaN and Inf values."""
    values = tensor.detach().cpu().double().flatten()
    finite = values[torch.isfinite(values)]
    stats = {
        "shape": list(tensor.shape),
        "num_elements": values.numel(),
        "nan_count": int(torch.isnan(values).sum()),
        "inf_count": int(torch.isinf(values).sum()),
        "zero_percent": 100.0 * float((values == 0).double().mean()) if values.numel() else 0.0,
        "mean": None, "std": None, "min": None, "max": None, "l1_norm": None, "l2_norm": None,
    }
    if finite.numel():
        stats.update(
            mean=finite.mean().item(), std=finite.std(unbiased=False).item(),
            min=finite.min().item(), max=finite.max().item(),
            l1_norm=finite.abs().sum().item(), l2_norm=finite.norm().item(),
        )
    return stats


def analyze_weights(model: nn.Module) -> dict:
    """Analyze every floating-point tensor in the model's state_dict (parameters and buffers).

    Returns overall stats, per-tensor stats, row-level stats of the final nn.Linear layer
    (the classifier in a CNN) and a list of anomalies. The model is never modified.
    """
    if not isinstance(model, nn.Module):
        raise TypeError(f"model must be a torch.nn.Module, got {type(model).__name__}")
    tensors = {name: t for name, t in model.state_dict().items() if t.is_floating_point()}
    if not tensors:
        raise ValueError("model has no floating-point weights to analyze")

    layers = {name: tensor_stats(t) for name, t in tensors.items()}
    overall = tensor_stats(torch.cat([t.detach().cpu().double().flatten() for t in tensors.values()]))
    overall.pop("shape")
    overall["num_tensors"] = len(tensors)

    anomalies = []
    for name, stats in layers.items():
        if stats["nan_count"] or stats["inf_count"]:
            anomalies.append({
                "type": "non_finite_weights", "location": name,
                "message": f"{stats['nan_count']} NaN and {stats['inf_count']} Inf values",
            })
        if stats["zero_percent"] >= HIGH_ZERO_PERCENT:
            anomalies.append({
                "type": "many_zero_weights", "location": name,
                "message": f"{stats['zero_percent']:.1f}% of the values are exactly zero",
            })

    output_layer_rows = None
    linear_layers = [(name, m) for name, m in model.named_modules() if isinstance(m, nn.Linear)]
    if linear_layers:
        name, layer = linear_layers[-1]
        rows = []
        for index, row in enumerate(layer.weight):
            row_stats = tensor_stats(row)
            row_stats.pop("shape")
            rows.append({"row": index, **row_stats})
        output_layer_rows = {"layer": f"{name}.weight", "rows": rows}

        norms = torch.tensor([r["l2_norm"] if r["l2_norm"] is not None else float("nan") for r in rows])
        median = norms.nanmedian()
        mad = (norms - median).abs().nanmedian()
        if mad > 0:
            robust_z = 0.6745 * (norms - median) / mad
            for index in (robust_z.abs() > ROW_OUTLIER_Z).nonzero().flatten().tolist():
                anomalies.append({
                    "type": "row_norm_outlier", "location": f"{name}.weight row {index}",
                    "message": (f"row L2 norm {norms[index]:.3f} vs median {median:.3f} "
                                f"across rows (robust z={robust_z[index]:.1f})"),
                })

    return {"overall": overall, "layers": layers, "output_layer_rows": output_layer_rows, "anomalies": anomalies}
