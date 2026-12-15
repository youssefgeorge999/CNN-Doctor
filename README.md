@"
# CNN Doctor

An LLM-powered system for diagnosing, repairing, and validating Convolutional Neural Networks (CNNs). CNN Doctor analyzes model architectures, weights, training behavior, and performance to identify potential issues, propose repair strategies, and evaluate their effectiveness through automated experiments.

## Project Structure

- `notebooks/`: Stage 1 notebooks (`01_simple_cnn.ipynb`, `02_deep_cnn.ipynb`) for healthy training, weight-space fault injection, and evaluation.
- `src/cnn_doctor/`: Core package (`analyzer`, `llm_agent`, `repair`, `validator`, `utils`).
- `artifacts/`: Generated checkpoints (`.pth`, gitignored), model configs, and experiment/ground-truth JSONs.
- `configs/`: Configuration files.
- `docs/`: System architecture documentation.
- `examples/` & `tests/`: Usage examples and tests.

## Setup

``````bash
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt