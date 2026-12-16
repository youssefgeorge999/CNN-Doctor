import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from cnn_doctor.analyzer import generate_report



class CIFAR10CNN(nn.Module):
    def __init__(self, num_classes=10, dropout=0.4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))



device = "cuda" if torch.cuda.is_available() else "cpu"
model = CIFAR10CNN().to(device)
ckpt_path = Path("artifacts/checkpoints/cifar10_cnn_corrupted.pth")
model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))


CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(CIFAR_MEAN, CIFAR_STD)])
test_set = datasets.CIFAR10("data", train=False, download=False, transform=transform)
test_loader = DataLoader(test_set, batch_size=500, shuffle=False)


report = generate_report(model, test_loader, model_name="cifar10_cnn_corrupted")

print(f"Accuracy: {report['behavior']['accuracy']:.4f} | Loss: {report['behavior']['loss']:.4f}")
print("\n=== Warnings Detected ===")
for w in report["warnings"]:
    print(f"- [{w['source']}] {w['type']} @ {w['location']}: {w['message']}")


out_path = Path("artifacts/experiments/cifar10_cnn_diagnostic_report.json")
out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(f"\nFull report saved to: {out_path}")