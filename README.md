<h1 align="center">PerceptronX-Lib</h1>

<p align="center">
  <strong>From-scratch-oriented Python perceptron library for studying regression and classification mechanics</strong><br>
  Exposes weight initialization, gradient descent, scaling checks, sigmoid/softmax activations, validation splitting, prediction, and metric scoring without hiding the math behind high-level abstractions.
</p>

<p align="center">
  <img alt="Status" src="https://img.shields.io/badge/status-learning%20library-blue">
  <img alt="Language" src="https://img.shields.io/badge/language-Python-3776AB">
  <img alt="Core" src="https://img.shields.io/badge/core-NumPy%20%2B%20pandas-orange">
  <img alt="Metrics" src="https://img.shields.io/badge/metrics-scikit--learn-informational">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-green">
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#what-this-repo-contains">Contents</a> ·
  <a href="#implemented-api">API</a> ·
  <a href="#features">Features</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#trust-boundaries--known-limitations">Limitations</a> ·
  <a href="#local-run--example">Usage</a>
</p>

---

## Overview

**PerceptronX-Lib** is a compact educational machine-learning library implemented in a single Python module (`PerceptronX/Perceptron.py`).

Its goal is to make core supervised-learning mechanics transparent: feature scaling validation, train/validation slicing, automatic task-type inference (`linear`, `binary`, or experimental `multi`), gradient-descent updates (up to `2,500,000` iterations with tolerance-based early stopping), sigmoid/softmax inference, and metric-based scoring.

```text
pandas DataFrame (X) + Series (y)
  ↓
Scaling check / optional scaling ('none' | 'minmax' | 'standard')
  ↓
Optional leading validation split (validation_split)
  ↓
Automatic task detection (y.nunique(): 2 → binary, 3–19 → multi*, else linear)
  ↓
Weight & bias initialization
  ↓
Gradient-descent loop (max 2,500,000 iterations, Δloss < tolerance stops)
  ↓
Validation score output (MSE or Accuracy)
  ↓
predict(X) / score(X, y, metrics)
```

> **\*Experimental multiclass warning:** When `2 < y.nunique() < 20`, the library prints an explicit red console warning noting that a single perceptron is intended for learning/demo purposes only and may yield poor accuracy on multiclass tasks.

---

## What This Repo Contains

| File | Purpose |
|---|---|
| `PerceptronX/Perceptron.py` | Complete `Perceptron` class and all helper functions (422 lines): optimization, loss, activations, scaling, validation, one-hot encoding, and scoring. |
| `LICENSE` | MIT License (Copyright 2025 Ajay Soni). |
| `README.md` | Project documentation. |

The repository does not currently include `pyproject.toml`, `setup.py`, automated tests, example notebooks, or a compiled package build.

---

## Implemented API

### Constructor

```python
Perceptron(
    learning_rate=0.001,
    validation_split=0.2,
    scaling="none",
    is_scaled=False,
    tolerance=1e-6,
)
```

| Parameter | Default | Description |
|---|---|---|
| `learning_rate` | `0.001` | Step size applied to weight and bias gradients each iteration. |
| `validation_split` | `0.2` | Fraction taken from the **start** of `X` and `y` (`iloc[:split]`) as a validation set when `> 0`. |
| `scaling` | `"none"` | Scaling mode: `"none"`, `"minmax"`, or `"standard"`. |
| `is_scaled` | `False` | Bypass the scaling sanity check when `scaling="none"` if data is already scaled. |
| `tolerance` | `1e-6` | Early-stopping threshold (`initial_loss - loss < tolerance`). |

### `fit(X, y)`

1. If `scaling == "none"` and `is_scaled == False`, checks every column with `is_standard_scaled()` / `is_minmax_scaled()` and raises `RuntimeError` if a column fails both checks.
2. Applies `m_scaler_fn` (`"minmax"`) or `s_scaler_fn` (`"standard"`) per column.
3. Splits the first `int(rows * validation_split)` rows as validation data when `validation_split > 0`.
4. Infers `self.data_type`:
   - `y.nunique() == 2` → `"binary"`
   - `2 < y.nunique() < 20` → `"multi"` (prints demo warning)
   - otherwise → `"linear"`
5. Initializes `weights`/`bias` (zeros for linear/binary; `np.random.randn(features, classes)` and zeros bias for multiclass).
6. Runs batch gradient descent for up to `2,500,000` iterations, logging progress (up to 15 prints, `time.sleep(0.2)`) for exact tolerance values `1e-5`, `1e-6`, `1e-7`, `1e-8`, and `1e-9`.
7. Evaluates and prints the validation score (`MSE` for linear, `Accuracy` for binary/multi) plus final bias and weights.
8. Returns `(self.weights, self.bias)`.

### `predict(X)`

Requires `fit()` to have run first (raises `ValueError` otherwise). Runs the same scaling check/transform as `fit()`, then returns:
- **Linear:** continuous `X @ weights + bias`.
- **Binary:** sigmoid probabilities thresholded strictly at `> 0.5` → `0` or `1`.
- **Multiclass:** `stable_softmax(X @ weights + bias)` → `np.argmax(..., axis=1)`.

### `score(X, y, metrics)`

Requires an explicit **third argument** (`metrics`). Supported values:

| Task (`self.data_type`) | Supported `metrics` Strings | Implementation |
|---|---|---|
| `linear` | `"mse"`, `"rmse"`, `"rmsle"` | `scikit-learn` regression metrics |
| `binary` | `"accuracy"`, `"precision"`, `"recall"`, `"f1"` | `scikit-learn` with `average="binary"` |
| `multi` | `"accuracy"`, `"precision"`, `"recall"`, `"f1"` | `scikit-learn` with `average="weighted"` |

---

## Features

| Area | Current Implementation |
|---|---|
| Gradient descent | Full-batch updates via `gradient_descent_optimisation()` for linear MSE, binary log-loss, and multiclass cross-entropy. |
| Numerically stable softmax | `stable_softmax()` shifts logits by row max before exponentiation. |
| Loss clipping | Binary log-loss clips predictions to `[1e-10, 1 - 1e-10]`; multiclass cross-entropy clips to `[1e-15, 1 - 1e-15]`. |
| Scaling validation | Heuristic checks `is_standard_scaled(tol_mean=1, tol_std=2)` and `is_minmax_scaled(tol_min=-1.5, tol_max=1.5)`. |
| Console feedback | Colored training headers, validation output, and multiclass caution via `colorama.Fore`. |
| Validation slicing | Built-in leading holdout split with immediate validation MSE or accuracy printout. |
| One-hot encoding | Custom `one_hot_encode(y, num_classes)` helper for multiclass targets. |

---

## Helper Functions Reference

| Function | Role |
|---|---|
| `gradient_descent_optimisation` | Computes gradients and updates weights/bias for linear, binary, and multiclass modes. |
| `predict_for_gradient_descent` | Forward pass returning raw linear outputs or sigmoid probabilities during training. |
| `predict` | Module-level inference helper (continuous, thresholded binary, or softmax argmax). |
| `sigmoid_fn` | Logistic sigmoid `1 / (1 + exp(-value))`. |
| `stable_softmax` | Row-max shifted softmax for numerical stability. |
| `cost_fn` | Computes MSE (linear), binary cross-entropy (binary), or categorical cross-entropy (multi). |
| `one_hot_encode` | Converts integer class labels into a `(N, num_classes)` one-hot matrix. |
| `s_scaler_fn` / `m_scaler_fn` | Pure-Python loop z-score and min-max scalers. |
| `is_standard_scaled` / `is_minmax_scaled` | Heuristic scaling checks on column statistics. |
| `validation_test` | Evaluates holdout validation MSE or accuracy. |

---

## Architecture

```mermaid
flowchart TD
  IN["pandas DataFrame X, Series y"] --> CHECK["Scaling Check / Transform"]
  CHECK --> SPLIT["Optional Validation Split (iloc[:split])"]
  SPLIT --> DETECT["Task Detection (binary / multi / linear)"]
  DETECT --> INIT["Initialize Weights & Bias"]
  INIT --> GD["gradient_descent_optimisation() Loop"]
  GD --> COST["cost_fn() — Stop when Δloss < tolerance"]
  COST -->|Continue| GD
  COST -->|Converged / Max Iter| VAL["validation_test()"]
  VAL --> API["Trained Model: predict(X) & score(X, y, metrics)"]
```

---

## Trust Boundaries & Known Limitations

1. **Educational scope** — designed to demonstrate perceptron math, not to replace production frameworks like scikit-learn or PyTorch.
2. **In-place DataFrame mutation** — `fit()`, `predict()`, and `score()` scale `X` in place via `X.loc[:, i] = ...` when `scaling` is `"minmax"` or `"standard"`; pass `.copy()` if you need the original DataFrame preserved.
3. **Independent scaling statistics** — `predict()` and `score()` recompute mean/std or min/max on the input `X` instead of reusing training statistics (which can cause train/test distribution skew on small or single-row batches).
4. **Unshuffled validation split** — `validation_split` slices the first `int(rows * validation_split)` rows without shuffling, so ordered datasets can bias validation scores.
5. **Heuristics & edge cases** — `initial_loss = 1e5` can trigger immediate early stopping if the first MSE exceeds `1e5`; `is_standard_scaled` only checks `mean < tol_mean` and `std < tol_std` (not `abs(mean)`); `y.nunique() < 20` treats regression targets with fewer than 20 unique values as multiclass.
6. **Hard-coded logging delays** — progress prints sleep `0.2s` up to 15 times for exact tolerance matches (`1e-5`–`1e-9`).
7. **No packaging or tests** — no `pyproject.toml`, `setup.py`, automated test suite, or model serialization format is committed.
8. **Unused imports** — `warnings`, `StandardScaler`, `MinMaxScaler`, and `train_test_split` are imported at the top of `Perceptron.py` but not currently used.

---

## Structure

```text
PerceptronX-Lib/
├── PerceptronX/
│   └── Perceptron.py   # Perceptron class & helper functions (422 lines)
├── LICENSE             # MIT License (Copyright 2025 Ajay Soni)
└── README.md           # Project documentation
```

---

## Local Run & Example

### Install dependencies

```bash
pip install numpy pandas scikit-learn colorama
```

### Usage example

```python
import pandas as pd
from PerceptronX.Perceptron import Perceptron

# X_train, X_test should be pandas DataFrames; y_train, y_test pandas Series
model = Perceptron(
    learning_rate=0.01,
    validation_split=0.2,
    scaling="standard",
    tolerance=1e-6,
)

weights, bias = model.fit(X_train.copy(), y_train)
preds = model.predict(X_test.copy())
acc = model.score(X_test.copy(), y_test, "accuracy")
print("Accuracy:", acc)
```

> Pass `.copy()` when using `scaling="standard"` or `scaling="minmax"` to avoid mutating your original DataFrames.

---

## Validation & Maturity

PerceptronX-Lib is an **educational learning library** with no automated tests, CI pipeline, or formal API stability contract. Do not treat example runs as general benchmarks of model accuracy.

---

## Important Notes

- Always provide the third `metrics` argument to `model.score(X, y, metrics)`.
- Match the chosen metric string to the inferred task type (`mse`/`rmse`/`rmsle` for linear; `accuracy`/`precision`/`recall`/`f1` for binary/multiclass).
- Avoid relying on multiclass mode beyond experimentation/learning.

---

## License

Released under the [MIT License](LICENSE) — Copyright (c) 2025 Ajay Soni.
