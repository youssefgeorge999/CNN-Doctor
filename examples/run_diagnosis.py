import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from cnn_doctor.llm_agent import diagnose_model

report_path = Path("artifacts/experiments/cifar10_cnn_diagnostic_report.json")
report = json.loads(report_path.read_text(encoding="utf-8"))

diagnosis = diagnose_model(report)

print(f"Model: {diagnosis.model_name} (confidence: {diagnosis.confidence:.2f})")
print(f"\nRoot Cause Summary:\n{diagnosis.root_cause_summary}")

print("\n=== Diagnosed Faults ===")
for f in diagnosis.diagnosed_faults:
    print(f"- [{f.severity}] {f.fault_type} @ {f.target_parameter} {f.affected_indices}: {f.evidence}")

print("\n=== Prioritized Repair Plan ===")
for step in sorted(diagnosis.repair_plan, key=lambda s: s.priority):
    print(f"{step.priority}. {step.action} -> {step.target_parameter} {step.target_indices}")
    print(f"   Rationale: {step.rationale}")