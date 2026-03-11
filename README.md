# RFandFriends

From-scratch regression forests for learning, experimentation, and side-by-side comparison with sklearn.

This repository implements a custom regression-tree ensemble inspired by Breiman's Random Forest, along with several randomized forest variants used as controlled ablations:

- `classic`: impurity-optimizing regression forest
- `pure_random`: random split feature and random threshold
- `totally_random`: fully random feature choice across all coordinates
- `centered`: midpoint splits
- `uniform`: one-feature uniform threshold splits
- `purf`: currently implemented with the same split rule as `uniform`

The project now includes:

- a characterization test suite that locks down model behavior
- estimator-level `random_state`
- regression OOB predictions and `oob_score_`
- recursive MDI feature importance aggregation
- modularized source files
- packaging metadata and CI scaffolding
- a benchmark sweep and generated showcase report

## Why This Repo Exists

The goal is educational clarity rather than raw speed. The code is written to make the mechanics of bagging, feature subsampling, split selection, aggregation, and out-of-bag evaluation easy to inspect and modify.

This makes the repository useful for:

- understanding how a random forest is built from scratch
- comparing classical RF against randomized split variants
- benchmarking a custom implementation against sklearn
- turning algorithm experiments into a portfolio-ready artifact

## Project Layout

- [`randomforest.py`](/Users/michaelmontemurri/Desktop/Classes/MATH%20533%20-%20Regression%20and%20ANOVA/RFandFriends/RFandFriends/randomforest.py): compatibility import surface
- [`forest.py`](/Users/michaelmontemurri/Desktop/Classes/MATH%20533%20-%20Regression%20and%20ANOVA/RFandFriends/RFandFriends/forest.py): `CustomRandomForestRegressor`
- [`tree.py`](/Users/michaelmontemurri/Desktop/Classes/MATH%20533%20-%20Regression%20and%20ANOVA/RFandFriends/RFandFriends/tree.py): recursive tree growth and prediction
- [`splitters.py`](/Users/michaelmontemurri/Desktop/Classes/MATH%20533%20-%20Regression%20and%20ANOVA/RFandFriends/RFandFriends/splitters.py): split-selection strategies
- [`importance.py`](/Users/michaelmontemurri/Desktop/Classes/MATH%20533%20-%20Regression%20and%20ANOVA/RFandFriends/RFandFriends/importance.py): MDI and MDA logic
- [`utils.py`](/Users/michaelmontemurri/Desktop/Classes/MATH%20533%20-%20Regression%20and%20ANOVA/RFandFriends/RFandFriends/utils.py): bootstrap sampling
- [`tests/test_randomforest_characterization.py`](/Users/michaelmontemurri/Desktop/Classes/MATH%20533%20-%20Regression%20and%20ANOVA/RFandFriends/RFandFriends/tests/test_randomforest_characterization.py): regression and behavior-locking tests
- [`benchmarks/benchmark_suite.py`](/Users/michaelmontemurri/Desktop/Classes/MATH%20533%20-%20Regression%20and%20ANOVA/RFandFriends/RFandFriends/benchmarks/benchmark_suite.py): benchmark sweep runner
- [`benchmarks/render_report.py`](/Users/michaelmontemurri/Desktop/Classes/MATH%20533%20-%20Regression%20and%20ANOVA/RFandFriends/RFandFriends/benchmarks/render_report.py): report and figure generator
- [`benchmarks/output/BENCHMARK_REPORT.md`](/Users/michaelmontemurri/Desktop/Classes/MATH%20533%20-%20Regression%20and%20ANOVA/RFandFriends/RFandFriends/benchmarks/output/BENCHMARK_REPORT.md): generated showcase report
- [`rf_demo.ipynb`](/Users/michaelmontemurri/Desktop/Classes/MATH%20533%20-%20Regression%20and%20ANOVA/RFandFriends/RFandFriends/rf_demo.ipynb): exploratory notebook

## Random Forest Behavior

In `classic` mode, the estimator now defaults to feature subsampling, so the default configuration behaves like a regression random forest rather than plain bagging.

The current implementation supports:

- bootstrap sampling per tree
- per-split feature subsampling in `classic` mode
- mean aggregation across trees
- OOB bookkeeping, OOB predictions, and `oob_score_`
- MDI and OOB-based MDA importance estimates

## Forest Variants

### Classic RF

At a node with response vector `y`, choose a random candidate feature subset and select the split with the largest variance reduction

`Delta = Var(y) - sum_c (n_c / n) Var(y_c)`

where `c` indexes the left and right children.

### Pure Random

Choose one feature uniformly from the candidate set, then sample a numeric threshold uniformly from that feature's observed range at the node. No impurity optimization is performed.

### Totally Random

Choose one feature uniformly from all columns, not only the feature-subsampled candidate set, then sample a random threshold or random categorical partition.

### Centered

Choose one feature uniformly and split at the midpoint of the feature range at the node:

`t = (min(x_j) + max(x_j)) / 2`

### Uniform

Choose one feature uniformly and sample a threshold uniformly inside the current node range:

`t ~ Uniform(min(x_j), max(x_j))`

### PURF

In this implementation, `purf` currently reuses the same one-feature uniform split rule as `uniform`.

## Benchmarks And Report

The repository includes a broad benchmark sweep across:

- dataset size
- feature count
- tree count
- sklearn RF vs all current custom variants

Generated outputs live in [`benchmarks/output`](/Users/michaelmontemurri/Desktop/Classes/MATH%20533%20-%20Regression%20and%20ANOVA/RFandFriends/RFandFriends/benchmarks/output).

Start with:

- [`benchmarks/output/BENCHMARK_REPORT.md`](/Users/michaelmontemurri/Desktop/Classes/MATH%20533%20-%20Regression%20and%20ANOVA/RFandFriends/RFandFriends/benchmarks/output/BENCHMARK_REPORT.md)
- [`benchmarks/output/benchmark_results.json`](/Users/michaelmontemurri/Desktop/Classes/MATH%20533%20-%20Regression%20and%20ANOVA/RFandFriends/RFandFriends/benchmarks/output/benchmark_results.json)

Headline results from the current generated report:

- sklearn RF wins the synthetic RMSE sweeps
- the custom `Classic RF` slightly outperforms sklearn on the bundled Titanic age-regression example
- the randomized variants are useful as ablations, but they are generally less accurate than `classic`

## Installation

With the current flat-module layout:

```bash
pip install -e .[dev]
```

## Running Tests

```bash
python -m pytest -q
```

## Running Benchmarks

Run the benchmark sweep:

```bash
python benchmarks/benchmark_suite.py
```

Render the report and plots from the generated results:

```bash
python benchmarks/render_report.py
```

## Example Usage

```python
import numpy as np
from forest import CustomRandomForestRegressor

X = np.random.randn(200, 5)
y = X[:, 0] - 0.5 * X[:, 1] ** 2

model = CustomRandomForestRegressor(
    n_trees=100,
    max_depth=10,
    forest_mode="classic",
    random_state=42,
)
model.fit(X, y)
preds = model.predict(X[:5])
print(preds)
print(model.oob_score_)
```

## Current Limitations

- regression only
- not API-compatible with sklearn estimators in every detail
- categorical split search is exponential in the number of categories
- sklearn remains much faster on the broad synthetic sweeps
- several random-split variants collapse to nearly identical behavior on fully numeric datasets

## Status

`main` remains the original branch.

The active development branch contains:

- characterization tests
- API cleanup
- OOB support
- modular refactor
- benchmark/report generation
- packaging metadata and CI
