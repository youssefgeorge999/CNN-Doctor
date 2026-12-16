"""Hybrid weight-space repair engine (preset tools + LLM custom_weight_edit + surgical fine-tuning)."""
import copy
import torch
from torch import nn
from torch.utils.data import DataLoader

from cnn_doctor.llm_agent.schemas import DiagnosisReport


def _get_param(model: nn.Module, param_name: str) -> torch.Tensor:
    params = dict(model.named_parameters())
    if param_name not in params:
        raise KeyError(f"Parameter '{param_name}' not found in model.")
    return params[param_name]


@torch.no_grad()
def rescale_rows(model: nn.Module, target_parameter: str, target_indices: list[int]) -> dict:
    """Rescale outlier rows in a 2D weight matrix to match the median L2 norm of healthy rows."""
    w = _get_param(model, target_parameter)
    row_norms = w.norm(dim=1)
    healthy_mask = torch.ones(w.shape[0], dtype=torch.bool, device=w.device)
    healthy_mask[target_indices] = False
    target_norm = row_norms[healthy_mask].median() if healthy_mask.any() else row_norms.median()

    details = {}
    for idx in target_indices:
        old_norm = float(row_norms[idx])
        if old_norm > 0:
            w[idx].mul_(target_norm / old_norm)
        details[idx] = {"old_norm": round(old_norm, 4), "new_norm": round(float(w[idx].norm()), 4)}
    return {"action": "rescale_rows", "parameter": target_parameter, "status": "ok", "details": details}


@torch.no_grad()
def reinit_zero_filters(model: nn.Module, target_parameter: str) -> dict:
    """Re-initialize dead (all-zero) filters/rows to match the std of healthy filters in the same tensor."""
    w = _get_param(model, target_parameter)
    flat = w.view(w.shape[0], -1)
    dead_mask = flat.abs().sum(dim=1) == 0
    dead_indices = dead_mask.nonzero().flatten().tolist()

    if not dead_indices:
        return {"action": "reinit_zero_filters", "parameter": target_parameter, "status": "ok", "reinitialized": 0}

    healthy_vals = flat[~dead_mask]
    healthy_std = float(healthy_vals.std()) if healthy_vals.numel() else 0.02
    for idx in dead_indices:
        w[idx].normal_(mean=0.0, std=healthy_std)

    return {
        "action": "reinit_zero_filters",
        "parameter": target_parameter,
        "status": "ok",
        "reinitialized": len(dead_indices),
        "total_filters": w.shape[0],
    }


@torch.no_grad()
def replace_non_finite(model: nn.Module, target_parameter: str) -> dict:
    """Replace NaN/Inf values in a parameter tensor with 0.0."""
    w = _get_param(model, target_parameter)
    bad_mask = ~torch.isfinite(w)
    count = int(bad_mask.sum())
    if count:
        w[bad_mask] = 0.0
    return {"action": "replace_non_finite", "parameter": target_parameter, "status": "ok", "replaced": count}


@torch.no_grad()
def custom_weight_edit(model: nn.Module, target_parameter: str, python_code: str) -> dict:
    """Execute an LLM-written PyTorch snippet on tensor `w` inside a restricted scope."""
    if not python_code or not python_code.strip():
        return {"action": "custom_weight_edit", "parameter": target_parameter, "status": "error", "error": "Empty python_code."}

    w = _get_param(model, target_parameter)
    before_norm = float(w.norm())
    safe_globals = {"__builtins__": {"abs": abs, "min": min, "max": max, "len": len, "range": range}}
    safe_locals = {"w": w, "torch": torch}

    try:
        exec(compile(python_code, "<llm_weight_edit>", "exec"), safe_globals, safe_locals)
    except Exception as exc:
        return {"action": "custom_weight_edit", "parameter": target_parameter, "status": "error", "error": str(exc)}

    return {
        "action": "custom_weight_edit",
        "parameter": target_parameter,
        "status": "ok",
        "code": python_code.strip(),
        "norm_before": round(before_norm, 4),
        "norm_after": round(float(w.norm()), 4),
    }


def fine_tune_layer(
    model: nn.Module,
    target_parameter: str,
    loader: DataLoader,
    epochs: int = 2,
    lr: float = 1e-3,
) -> dict:
    """Surgically fine-tune only `target_parameter` (and its bias + output head) for a few epochs."""
    device = next(model.parameters()).device
    linear_layers = [name for name, m in model.named_modules() if isinstance(m, nn.Linear)]
    head_prefix = linear_layers[-1] if linear_layers else ""
    target_bias = target_parameter.replace(".weight", ".bias")

    trainable = []
    for name, p in model.named_parameters():
        is_target = name in (target_parameter, target_bias) or (head_prefix and name.startswith(head_prefix))
        p.requires_grad = is_target
        if is_target:
            trainable.append(name)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    criterion = nn.CrossEntropyLoss()
    was_training = model.training
    model.train()

    last_loss = 0.0
    try:
        for _ in range(epochs):
            total_loss, seen = 0.0, 0
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(x), y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * x.size(0)
                seen += x.size(0)
            last_loss = total_loss / max(seen, 1)
    finally:
        for p in model.parameters():
            p.requires_grad = True
        model.train(was_training)

    return {
        "action": "fine_tune_layer",
        "parameter": target_parameter,
        "status": "ok",
        "epochs": epochs,
        "trainable_params": trainable,
        "final_loss": round(last_loss, 4),
    }


def apply_repair_plan(
    model: nn.Module,
    diagnosis: DiagnosisReport,
    loader: DataLoader | None = None,
) -> tuple[nn.Module, list[dict]]:
    """Clone the corrupted model and execute every RepairStep in priority order."""
    repaired = copy.deepcopy(model)
    logs = []
    for step in sorted(diagnosis.repair_plan, key=lambda s: s.priority):
        if step.action == "rescale_rows":
            logs.append(rescale_rows(repaired, step.target_parameter, step.target_indices))
        elif step.action == "reinit_zero_filters":
            logs.append(reinit_zero_filters(repaired, step.target_parameter))
        elif step.action == "replace_non_finite":
            logs.append(replace_non_finite(repaired, step.target_parameter))
        elif step.action == "custom_weight_edit":
            logs.append(custom_weight_edit(repaired, step.target_parameter, step.python_code or ""))
        elif step.action == "fine_tune_layer":
            if loader is None:
                logs.append({"action": "fine_tune_layer", "parameter": step.target_parameter, "status": "skipped", "reason": "No loader"})
            else:
                logs.append(fine_tune_layer(repaired, step.target_parameter, loader))
        else:
            logs.append({"action": step.action, "parameter": step.target_parameter, "status": "skipped"})
    return repaired, logs