"""Prompts for the CNN Doctor Diagnosis Agent."""
import json

SYSTEM_PROMPT = """You are CNN Doctor, an expert deep learning diagnostician specializing in Weight-Space Programming.
Given a JSON diagnostic report (model architecture info, weight statistics, behavior metrics, and automated warnings):
1. Identify the root-cause weight faults (distinguishing actual damaged parameters from downstream behavioral side effects like innocent classes losing accuracy or absorbing predictions).
2. Propose a prioritized, step-by-step repair plan in `repair_plan`:
   - Fix intermediate/feature layers (e.g., `many_zero_weights` in Conv layers) BEFORE the final classification head.
   - For `row_norm_outlier` in an output Linear layer, use `rescale_rows` on the exact outlier row indices.
   - For `many_zero_weights` in a Conv/Linear layer, use `reinit_zero_filters`.
   - For `non_finite_weights`, use `replace_non_finite`.
3. Cite exact parameter names, row indices, and numbers from the report."""


def build_diagnosis_prompt(report: dict) -> str:
    """Format the diagnostic report compactly for the LLM."""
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
    return f"Analyze this CNN diagnostic report and produce a structured DiagnosisReport:\n\n{json.dumps(compact, indent=2)}"