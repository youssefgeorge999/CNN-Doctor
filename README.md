# CNN Doctor

An LLM-powered **Weight-Space Programming** agent for diagnosing, repairing, and validating corrupted Convolutional Neural Networks (CNNs). Instead of blindly retraining an entire model from scratch, CNN Doctor inspects weight statistics and per-class behavior, uses an LLM reasoning loop to pinpoint faulty layers and neurons/filters, applies targeted surgical repairs, and validates recovery against a healthy baseline.

> Inspired by *Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights* (Takehi et al., 2026).

---

## Architecture

CNN Doctor runs an iterative **LangGraph** state machine (`analyze → diagnose → repair → validate`):

1. **Diagnostic Analyzer (`src/cnn_doctor/analyzer/`)**
   - `weight_analyzer.py`: Computes parameter-level statistics (L2 norms per row/filter, dead/zeroed filters, NaN/Inf checks, healthy vs. corrupted deltas).
   - `behavior_analyzer.py`: Evaluates per-class test accuracy and confusion patterns.
   - `report_generator.py`: Builds a structured diagnostic report for the LLM agent.
2. **LLM Diagnosis Agent (`src/cnn_doctor/llm_agent/`)**
   - `schemas.py`, `prompts.py`, `agent.py`, `graph.py`: Uses Gemini (`gemini-3.5-flash-lite` with fallback to `gemini-3-flash-preview` and `gemini-2.5-pro`) via `langchain-google-genai` to output a structured `DiagnosisReport` and `RepairPlan`, iterating with validation feedback if needed.
3. **Hybrid Repair Engine (`src/cnn_doctor/repair/weight_repair.py`)**
   - Surgical weight-space operations: `rescale_rows`, `reinit_zero_filters`, `replace_non_finite`, `custom_weight_edit`, and targeted `fine_tune_layer`.
4. **Repair Validator (`src/cnn_doctor/validator/repair_validator.py`)**
   - `validate_repair`: Measures accuracy recovery ratio and L2 weight recovery ratio after each repair iteration.

---

## Benchmark Results

Evaluated across three fault-injection benchmarks (single-layer classifier corruption on MNIST and simultaneous multi-fault Conv + classifier corruption on CIFAR-10):

| Model | Dataset | Fault Injected | Before Acc | After Acc | Acc Recovery | Weight Recovery | Iterations |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **SimpleCNN** | MNIST | `classifier.3.weight` (rows 6 & 8) | 84.20% | **93.45%** | 62.33% | 70.16% | 1 |
| **DeepCNN** | MNIST | `classifier.4.weight` (rows 7 & 8) | 82.75% | **96.56%** | 82.84% | 70.66% | 1 |
| **CIFAR10CNN** | CIFAR-10 | `features.7.weight` (60% dead filters) + `classifier.4.weight` (rows 7 & 8) | 20.20% | **81.77%** | 95.04% | -116.77%* | 2 |

*\*Negative L2 weight recovery on `CIFAR10CNN` reflects permutation symmetry: re-initialized Conv filters converged to a new, functionally equivalent feature basis during targeted fine-tuning rather than the exact original weight coordinates.*

---

## Project Structure

```text
CNN Doctor/
├── notebooks/
│   ├── 01_simple_cnn_simplified.ipynb      # SimpleCNN training & fault injection (MNIST)
│   ├── 02_deep_cnn_simplified.ipynb        # DeepCNN training & fault injection (MNIST)
│   ├── 03_cifar10_multifault.ipynb         # CIFAR10CNN multi-fault injection (CIFAR-10)
│   └── 04_benchmark_and_evaluation.ipynb   # Ground-truth comparison, weight & confusion plots
├── src/cnn_doctor/
│   ├── analyzer/                           # Weight & behavior diagnostics
│   ├── llm_agent/                          # LangGraph + Gemini diagnosis & repair loop
│   ├── repair/                             # Surgical weight repair & targeted fine-tuning
│   └── validator/                          # Accuracy & weight recovery validation
├── examples/
│   └── run_benchmark.py                    # End-to-end benchmark runner
├── artifacts/                              # Saved checkpoints & experiment JSON results
└── .env                                    # GOOGLE_API_KEY (ignored by git)
```

---

## Quickstart

### 1. Environment Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
```

Create a `.env` file in the project root:
```env
GOOGLE_API_KEY=your_gemini_api_key_here
```

### 2. Run Notebooks & Benchmark
1. Run notebooks `01` through `03` in `notebooks/` to generate the healthy/corrupted checkpoints and fault ground-truth JSONs in `artifacts/`.
2. Run the full end-to-end repair benchmark:
   ```powershell
   python examples/run_benchmark.py
   ```
3. Run `notebooks/04_benchmark_and_evaluation.ipynb` to inspect parameter-level recovery, ground-truth alignment, per-class accuracy, and confusion matrices.
