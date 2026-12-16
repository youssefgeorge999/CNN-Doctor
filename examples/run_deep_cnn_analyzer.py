import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from cnn_doctor.analyzer import generate_report



class DeepCNN(nn.Module):
    def __init__(self, num_classes=10, dropout=0.4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))



device = "cuda" if torch.cuda.is_available() else "cpu"
model = DeepCNN().to(device)
ckpt_path = Path("artifacts/checkpoints/deep_cnn_corrupted.pth")
model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))


transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
test_set = datasets.MNIST("data", train=False, download=False, transform=transform)
test_loader = DataLoader(test_set, batch_size=1000, shuffle=False)


report = generate_report(model, test_loader, model_name="deep_cnn_corrupted")

print(f"Accuracy: {report['behavior']['accuracy']:.4f} | Loss: {report['behavior']['loss']:.4f}")
print("\n=== Warnings Detected ===")
for w in report["warnings"]:
    print(f"- [{w['source']}] {w['type']} @ {w['location']}: {w['message']}")


out_path = Path("artifacts/experiments/deep_cnn_diagnostic_report.json")
out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(f"\nFull report saved to: {out_path}")