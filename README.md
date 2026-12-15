@"
# CNN Doctor

An LLM-powered system for diagnosing, repairing, and validating Convolutional Neural Networks (CNNs). CNN Doctor analyzes model architectures, weights, training behavior, and performance to identify potential issues, propose repair strategies, and evaluate their effectiveness through automated experiments.

## Current Progress

- **Stage 1 — Model Setup & Fault Injection (`notebooks/`):**
  - `01_simple_cnn_simplified (1).ipynb` & `02_deep_cnn_simplified.ipynb`: Train healthy `SimpleCNN` and `DeepCNN` models on MNIST, inject calibrated weight-space faults into the output layer, and save checkpoints, configs, and ground truth.
- **Stage 2 — Diagnostic Analyzer (`src/cnn_doctor/analyzer/`):**
  - `weight_analyzer.py`: Computes layer/tensor stats and detects anomalies (e.g. NaN/Inf, zeroed weights, and output-layer row-norm outliers via robust z-score).
  - `behavior_analyzer.py`: Evaluates loss, accuracy, per-class metrics, prediction bias, and overconfidence.
  - `report_generator.py`: Combines weight and behavior analyses into a JSON diagnostic report.
  - `examples/run_analyzer.py`: Runs the analyzer on a corrupted checkpoint and saves `simple_cnn_diagnostic_report.json`.

## Setup & Run

``````powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python examples/run_analyzer.py