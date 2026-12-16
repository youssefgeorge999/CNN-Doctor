import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from cnn_doctor.analyzer import analyze_behavior
from cnn_doctor.llm_agent import diagnose_model
from cnn_doctor.repair import apply_repair_plan


class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(32 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


device = "cuda" if torch.cuda.is_available() else "cpu"
corrupted = SimpleCNN().to(device)
corrupted.load_state_dict(torch.load("artifacts/checkpoints/simple_cnn_corrupted.pth", map_location=device, weights_only=True))

tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
test_loader = DataLoader(datasets.MNIST("data", train=False, download=False, transform=tf), batch_size=1000)

report = json.loads(Path("artifacts/experiments/simple_cnn_diagnostic_report.json").read_text(encoding="utf-8"))
diagnosis = diagnose_model(report)
repaired, logs = apply_repair_plan(corrupted, diagnosis)

before = analyze_behavior(corrupted, test_loader)
after = analyze_behavior(repaired, test_loader)


print("\n=== 1. Problem & Side Effects (Diagnosis) ===")
print(diagnosis.root_cause_summary)
for f in diagnosis.diagnosed_faults:
    print(f"- [{f.severity}] {f.fault_type} @ {f.target_parameter} {f.affected_indices}: {f.evidence}")

print("\n=== 2. Repair Plan & Tools Used ===")
for step in sorted(diagnosis.repair_plan, key=lambda s: s.priority):
    print(f"{step.priority}. Tool: {step.action} | Target: {step.target_parameter} {step.target_indices}")
    if step.python_code:
        print(f"   Code: {step.python_code}")
    print(f"   Rationale: {step.rationale}")

print("\n=== 3. Execution Logs & Result ===")
for log in logs:
    print(f"- Executed: {log}")
print(f"Accuracy Before: {before['accuracy']:.4f} -> After: {after['accuracy']:.4f}")