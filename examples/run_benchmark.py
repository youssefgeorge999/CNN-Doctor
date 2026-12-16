"""End-to-End LangGraph Benchmark across SimpleCNN, DeepCNN, and CIFAR10CNN."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from cnn_doctor.llm_agent import build_doctor_graph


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


class DeepCNN(nn.Module):
    def __init__(self, num_classes=10, dropout=0.4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * 7 * 7, 256), nn.ReLU(), nn.Dropout(dropout), nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class CIFAR10CNN(nn.Module):
    def __init__(self, num_classes=10, dropout=0.4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(256 * 4 * 4, 256), nn.ReLU(), nn.Dropout(dropout), nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def get_loaders():
    mnist_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    mnist_loader = DataLoader(datasets.MNIST("data", train=False, download=False, transform=mnist_tf), batch_size=1000)

    cifar_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    cifar_loader = DataLoader(datasets.CIFAR10("data", train=False, download=False, transform=cifar_tf), batch_size=500)
    return mnist_loader, cifar_loader


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mnist_loader, cifar_loader = get_loaders()
    graph = build_doctor_graph()

    cases = [
        ("simple_cnn", SimpleCNN, mnist_loader),
        ("deep_cnn", DeepCNN, mnist_loader),
        ("cifar10_cnn", CIFAR10CNN, cifar_loader),
    ]

    summary = []
    for name, cls, loader in cases:
        print(f"\n=== Running CNN Doctor on {name} ===")
        corrupted = cls().to(device)
        corrupted.load_state_dict(torch.load(f"artifacts/checkpoints/{name}_corrupted.pth", map_location=device, weights_only=True))

        healthy = cls().to(device)
        healthy.load_state_dict(torch.load(f"artifacts/checkpoints/{name}_healthy.pth", map_location=device, weights_only=True))

        final_state = graph.invoke({
            "model_name": name,
            "corrupted_model": corrupted,
            "current_model": corrupted,
            "healthy_model": healthy,
            "loader": loader,
            "report": {},
            "diagnosis": None,
            "repair_logs": [],
            "validation": {},
            "iteration": 0,
            "max_iterations": 2,
            "history": [],
        })

        repaired_ckpt = Path(f"artifacts/checkpoints/{name}_repaired.pth")
        torch.save({k: v.detach().cpu() for k, v in final_state["current_model"].state_dict().items()}, repaired_ckpt)

        result_path = Path(f"artifacts/experiments/{name}_repair_result.json")
        result_path.write_text(json.dumps({
            "model_name": name,
            "iterations_used": final_state["iteration"],
            "final_validation": final_state["validation"],
            "history": final_state["history"],
        }, indent=2), encoding="utf-8")

        v = final_state["validation"]
        row = {
            "model": name,
            "iters": final_state["iteration"],
            "healthy_acc": v["healthy_accuracy"],
            "before_acc": v["accuracy_before"],
            "after_acc": v["accuracy_after"],
            "acc_recovery": v["accuracy_recovery_ratio"],
            "weight_recovery": v["weight_recovery_ratio"],
        }
        summary.append(row)
        print(f"Done {name}: {v['accuracy_before']:.4f} -> {v['accuracy_after']:.4f} "
              f"(Acc Recovery: {v['accuracy_recovery_ratio']:.2%}, Weight Recovery: {v['weight_recovery_ratio']:.2%})")

    Path("artifacts/experiments/benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== Final Benchmark Summary ===")
    for r in summary:
        print(r)


if __name__ == "__main__":
    main()