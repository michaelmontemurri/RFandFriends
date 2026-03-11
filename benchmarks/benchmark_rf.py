import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parents[1]
TITANIC_TRAIN = REPO_ROOT / "titanic" / "train.csv"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from forest import CustomRandomForestRegressor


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
    y = (
        2.0 * X[:, 0]
        + 3.0 * np.sin(X[:, 1])
        + 0.5 * X[:, 2] ** 2
        + rng.normal(0.0, 1.0, size=n_samples)
    )
    return train_test_split(X, y, test_size=0.2, random_state=42)


def evaluate_models(X_train, X_test, y_train, y_test, n_trees, max_depth, random_state):
    results = {}

    sklearn_model = RandomForestRegressor(
        n_estimators=n_trees,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=1,
    )
    start = time.perf_counter()
    sklearn_model.fit(X_train, y_train)
    sklearn_runtime = time.perf_counter() - start
    sklearn_pred = sklearn_model.predict(X_test)

    custom_model = CustomRandomForestRegressor(
        n_trees=n_trees,
        max_depth=max_depth,
        forest_mode="classic",
        random_state=random_state,
    )
    start = time.perf_counter()
    custom_model.fit(X_train, y_train, n_jobs=1)
    custom_runtime = time.perf_counter() - start
    custom_pred = custom_model.predict(X_test)

    results["sklearn"] = {
        "rmse": float(np.sqrt(mean_squared_error(y_test, sklearn_pred))),
        "fit_seconds": sklearn_runtime,
    }
    results["custom"] = {
        "rmse": float(np.sqrt(mean_squared_error(y_test, custom_pred))),
        "fit_seconds": custom_runtime,
        "oob_score": None if np.isnan(custom_model.oob_score_) else float(custom_model.oob_score_),
    }
    return results


def main():
    parser = argparse.ArgumentParser(description="Benchmark custom RF against sklearn.")
    parser.add_argument("--trees", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=10)
    parser.add_argument("--synthetic-samples", type=int, default=500)
    parser.add_argument("--synthetic-features", type=int, default=5)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    synth_split = make_synthetic_regression(
        n_samples=args.synthetic_samples,
        n_features=args.synthetic_features,
        random_state=args.random_state,
    )
    titanic_split = load_titanic_age_regression()

    report = {
        "config": {
            "trees": args.trees,
            "max_depth": args.max_depth,
            "random_state": args.random_state,
        },
        "synthetic_regression": evaluate_models(
            *synth_split,
            n_trees=args.trees,
            max_depth=args.max_depth,
            random_state=args.random_state,
        ),
        "titanic_age_regression": evaluate_models(
            *titanic_split,
            n_trees=args.trees,
            max_depth=args.max_depth,
            random_state=args.random_state,
        ),
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
