import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from forest import CustomRandomForestRegressor


TITANIC_TRAIN = REPO_ROOT / "titanic" / "train.csv"
OUTPUT_DIR = REPO_ROOT / "benchmarks" / "output"

CUSTOM_VARIANTS = [
    ("classic", "Classic RF"),
    ("pure_random", "Pure Random"),
    ("totally_random", "Totally Random"),
    ("centered", "Centered"),
    ("uniform", "Uniform"),
    ("purf", "PURF"),
]


def load_titanic_age_regression():
    rows = []
    with TITANIC_TRAIN.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if row["Age"] == "":
                continue
            rows.append(
                [
                    float(row["Survived"]),
                    float(row["Pclass"]),
                    1.0 if row["Sex"] == "male" else 0.0,
                    float(row["SibSp"]),
                    float(row["Age"]),
                ]
            )

    data = np.asarray(rows, dtype=float)
    X = data[:, :-1]
    y = data[:, -1]
    return train_test_split(X, y, test_size=0.2, random_state=42)


def make_synthetic_regression(n_samples, n_features, random_state):
    rng = np.random.RandomState(random_state)
    X = rng.uniform(-10.0, 10.0, size=(n_samples, n_features))
    signal = (
        2.5 * X[:, 0]
        + 2.0 * np.sin(X[:, 1])
        + 0.75 * X[:, 2] ** 2
        + 1.25 * np.where(X[:, 3] > 0.0, 1.0, -1.0)
    )
    if n_features > 4:
        signal = signal + 0.15 * np.sum(X[:, 4:], axis=1)
    noise = rng.normal(0.0, 1.5, size=n_samples)
    y = signal + noise
    return train_test_split(X, y, test_size=0.2, random_state=42)


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def evaluate_sklearn(X_train, X_test, y_train, y_test, n_trees, max_depth, random_state):
    model = RandomForestRegressor(
        n_estimators=n_trees,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=1,
    )
    started = time.perf_counter()
    model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - started
    preds = model.predict(X_test)
    return {
        "family": "sklearn",
        "variant": "sklearn_rf",
        "variant_label": "sklearn RF",
        "rmse": rmse(y_test, preds),
        "r2": float(r2_score(y_test, preds)),
        "fit_seconds": fit_seconds,
        "oob_score": None,
    }


def evaluate_custom_variant(
    mode, label, X_train, X_test, y_train, y_test, n_trees, max_depth, random_state
):
    model = CustomRandomForestRegressor(
        n_trees=n_trees,
        max_depth=max_depth,
        forest_mode=mode,
        random_state=random_state,
    )
    started = time.perf_counter()
    model.fit(X_train, y_train, n_jobs=1)
    fit_seconds = time.perf_counter() - started
    preds = model.predict(X_test)
    return {
        "family": "custom",
        "variant": mode,
        "variant_label": label,
        "rmse": rmse(y_test, preds),
        "r2": float(r2_score(y_test, preds)),
        "fit_seconds": fit_seconds,
        "oob_score": None if np.isnan(model.oob_score_) else float(model.oob_score_),
    }


def run_synthetic_sweep(sample_sizes, feature_counts, tree_counts, max_depth, random_state):
    rows = []

    for n_samples in sample_sizes:
        X_train, X_test, y_train, y_test = make_synthetic_regression(
            n_samples=n_samples, n_features=5, random_state=random_state
        )
        baseline = {
            "dataset": "synthetic_size_sweep",
            "sweep": "sample_size",
            "sweep_value": n_samples,
            "n_samples": n_samples,
            "n_features": 5,
            "n_trees": 100,
        }
        rows.append(
            baseline
            | evaluate_sklearn(X_train, X_test, y_train, y_test, 100, max_depth, random_state)
        )
        for mode, label in CUSTOM_VARIANTS:
            rows.append(
                baseline
                | evaluate_custom_variant(
                    mode,
                    label,
                    X_train,
                    X_test,
                    y_train,
                    y_test,
                    100,
                    max_depth,
                    random_state,
                )
            )

    for n_features in feature_counts:
        X_train, X_test, y_train, y_test = make_synthetic_regression(
            n_samples=500, n_features=n_features, random_state=random_state
        )
        baseline = {
            "dataset": "synthetic_feature_sweep",
            "sweep": "feature_count",
            "sweep_value": n_features,
            "n_samples": 500,
            "n_features": n_features,
            "n_trees": 100,
        }
        rows.append(
            baseline
            | evaluate_sklearn(X_train, X_test, y_train, y_test, 100, max_depth, random_state)
        )
        for mode, label in CUSTOM_VARIANTS:
            rows.append(
                baseline
                | evaluate_custom_variant(
                    mode,
                    label,
                    X_train,
                    X_test,
                    y_train,
                    y_test,
                    100,
                    max_depth,
                    random_state,
                )
            )

    X_train, X_test, y_train, y_test = make_synthetic_regression(
        n_samples=500, n_features=5, random_state=random_state
    )
    for n_trees in tree_counts:
        baseline = {
            "dataset": "synthetic_tree_sweep",
            "sweep": "tree_count",
            "sweep_value": n_trees,
            "n_samples": 500,
            "n_features": 5,
            "n_trees": n_trees,
        }
        rows.append(
            baseline
            | evaluate_sklearn(X_train, X_test, y_train, y_test, n_trees, max_depth, random_state)
        )
        for mode, label in CUSTOM_VARIANTS:
            rows.append(
                baseline
                | evaluate_custom_variant(
                    mode,
                    label,
                    X_train,
                    X_test,
                    y_train,
                    y_test,
                    n_trees,
                    max_depth,
                    random_state,
                )
            )

    return rows


def run_titanic_variant_comparison(tree_count, max_depth, random_state):
    X_train, X_test, y_train, y_test = load_titanic_age_regression()
    rows = []
    baseline = {
        "dataset": "titanic_variant_comparison",
        "sweep": "variant",
        "sweep_value": tree_count,
        "n_samples": int(X_train.shape[0] + X_test.shape[0]),
        "n_features": int(X_train.shape[1]),
        "n_trees": tree_count,
    }
    rows.append(
        baseline
        | evaluate_sklearn(X_train, X_test, y_train, y_test, tree_count, max_depth, random_state)
    )
    for mode, label in CUSTOM_VARIANTS:
        rows.append(
            baseline
            | evaluate_custom_variant(
                mode,
                label,
                X_train,
                X_test,
                y_train,
                y_test,
                tree_count,
                max_depth,
                random_state,
            )
        )
    return rows


def variant_definitions():
    return [
        {
            "variant": "Classic RF",
            "code": "classic",
            "math": (
                r"At each node choose $m$ candidate features uniformly at random, "
                r"evaluate variance reduction $\Delta = Var(y) - \sum_{c \in \{L,R\}} \frac{n_c}{n} Var(y_c)$, "
                r"and split on the feature-threshold pair with maximal $\Delta$."
            ),
        },
        {
            "variant": "Pure Random",
            "code": "pure_random",
            "math": (
                r"Choose one candidate feature uniformly from the current feature subset, then choose a threshold "
                r"$t \sim \mathcal{U}(\min x_j, \max x_j)$ or a random category subset, without optimizing impurity."
            ),
        },
        {
            "variant": "Totally Random",
            "code": "totally_random",
            "math": (
                r"Choose a feature uniformly from all coordinates and then choose a random threshold or category subset, "
                r"ignoring impurity and ignoring feature subsampling."
            ),
        },
        {
            "variant": "Centered",
            "code": "centered",
            "math": (
                r"Choose one feature uniformly and split at the midpoint "
                r"$t = (\min x_j + \max x_j)/2$ of the feature range at the current node."
            ),
        },
        {
            "variant": "Uniform",
            "code": "uniform",
            "math": (
                r"Choose one feature uniformly and sample the threshold "
                r"$t \sim \mathcal{U}(\min x_j, \max x_j)$ inside the current node's range."
            ),
        },
        {
            "variant": "PURF",
            "code": "purf",
            "math": (
                r"In this implementation PURF reuses the same one-feature uniform split rule as `uniform`; "
                r"the label is kept to support literature comparisons."
            ),
        },
    ]


def summarize_results(rows):
    summary = {
        "best_rmse_by_dataset": {},
        "fastest_fit_by_dataset": {},
    }
    datasets = sorted({row["dataset"] for row in rows})
    for dataset in datasets:
        subset = [row for row in rows if row["dataset"] == dataset]
        best_rmse = min(subset, key=lambda row: row["rmse"])
        fastest = min(subset, key=lambda row: row["fit_seconds"])
        summary["best_rmse_by_dataset"][dataset] = {
            "variant_label": best_rmse["variant_label"],
            "rmse": best_rmse["rmse"],
            "family": best_rmse["family"],
        }
        summary["fastest_fit_by_dataset"][dataset] = {
            "variant_label": fastest["variant_label"],
            "fit_seconds": fastest["fit_seconds"],
            "family": fastest["family"],
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description="Run side-by-side random forest benchmark sweeps.")
    parser.add_argument("--max-depth", type=int, default=10)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--sample-sizes", nargs="+", type=int, default=[100, 300, 800])
    parser.add_argument("--feature-counts", nargs="+", type=int, default=[5, 10, 25])
    parser.add_argument("--tree-counts", nargs="+", type=int, default=[10, 50, 100])
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    rows = []
    rows.extend(
        run_synthetic_sweep(
            sample_sizes=args.sample_sizes,
            feature_counts=args.feature_counts,
            tree_counts=args.tree_counts,
            max_depth=args.max_depth,
            random_state=args.random_state,
        )
    )
    rows.extend(
        run_titanic_variant_comparison(
            tree_count=max(args.tree_counts),
            max_depth=args.max_depth,
            random_state=args.random_state,
        )
    )

    payload = {
        "config": {
            "max_depth": args.max_depth,
            "random_state": args.random_state,
            "sample_sizes": args.sample_sizes,
            "feature_counts": args.feature_counts,
            "tree_counts": args.tree_counts,
        },
        "variant_definitions": variant_definitions(),
        "summary": summarize_results(rows),
        "results": rows,
    }

    output_path = OUTPUT_DIR / "benchmark_results.json"
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote benchmark results to {output_path}")


if __name__ == "__main__":
    main()
