"""Prompts for the CNN Doctor Diagnosis Agent."""
import json

SYSTEM_PROMPT = """You are CNN Doctor, an expert deep learning diagnostician specializing in Weight-Space Programming.
Given a JSON diagnostic report (model architecture info, weight statistics, behavior metrics, and automated warnings):
1. Identify the root-cause weight faults (distinguishing actual damaged parameters from downstream behavioral side effects).
2. Propose a prioritized, step-by-step repair plan in `repair_plan`:
   - Fix intermediate/feature layers (e.g., `many_zero_weights` in Conv layers) BEFORE the final classification head.
   - Use preset actions for standard faults:
     * `rescale_rows` for `row_norm_outlier` in a Linear layer.
     * `reinit_zero_filters` for `many_zero_weights`.
     * `replace_non_finite` for `non_finite_weights`.
   - Use `custom_weight_edit` with `python_code` when a fault needs a custom tensor operation (e.g., clamping, sign flipping, or custom scaling). In `python_code`, modify `w` (the target tensor) in-place using `torch` (e.g., `w[7] *= -1.0` or `w.clamp_(-0.5, 0.5)`).
3. Cite exact parameter names, row indices, and numbers from the report."""


def build_diagnosis_prompt(report: dict, feedback: dict | None = None) -> str:
    """Format the diagnostic report (and optional previous-iteration feedback) for the LLM."""
    compact = {
        "model_info": report.get("model_info"),
        "warnings": report.get("warnings"),
        "behavior_summary": {
            k: report["behavior"][k]
            for k in ("accuracy", "loss", "mean_confidence", "per_class", "prediction_distribution")
            if report.get("behavior") and k in report["behavior"]
        },
        "weights_summary": {
            "overall": report["weights"]["overall"] if report.get("weights") else None,
            "output_layer_rows": report["weights"]["output_layer_rows"] if report.get("weights") else None,
            "flagged_layers": {
                name: stats
                for name, stats in (report.get("weights", {}).get("layers") or {}).items()
                if stats.get("nan_count") or stats.get("inf_count") or stats.get("zero_percent", 0) >= 10.0
            },
        },
    }
    if feedback:
        compact["previous_attempt_feedback"] = feedback
    return f"Analyze this CNN diagnostic report and produce a structured DiagnosisReport:\n\n{json.dumps(compact, indent=2)}"