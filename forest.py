from typing import Optional, Sequence

import numpy as np
from joblib import Parallel, delayed, cpu_count
from sklearn.metrics import r2_score

from importance import feature_importances_mda, feature_importances_mdi
from tree import DecisionTree
from utils import bootstrap_sample


class CustomRandomForestRegressor:
    """
    Regression forest with a standard random-forest mode plus experimental variants.

    In "classic" mode, the estimator uses bootstrap sampling and defaults to
    per-split feature subsampling, which makes the default configuration align
    with a Breiman-style regression random forest.

    The other modes keep the same bagging/bootstrap shell but replace the split
    selection rule with experimental randomized alternatives:
      - 'classic'
      - 'pure_random'
      - 'totally_random'
      - 'centered'
      - 'uniform'
      - 'purf'
    """

    def __init__(
        self,
        n_trees: int = 100,
        max_depth: int = 10,
        subset_features: Optional[bool] = None,
        forest_mode: str = "classic",
        cat_cols: Optional[Sequence[int]] = None,
        random_state: Optional[int] = None,
    ) -> None:
        print(f"Initializing RandomForestRegressor with forest_mode={forest_mode}")
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.forest_mode = forest_mode.lower()
        self.subset_features = (
            self.forest_mode == "classic" if subset_features is None else subset_features
        )
        self.cat_cols = set(cat_cols) if cat_cols else set()
        self.random_state = random_state

        self.trees = []
        self.oob_masks = []
        self.X_ = None
        self.y_ = None
        self.oob_prediction_ = None
        self.oob_score_ = None

    def fit(self, X: np.ndarray, y: np.ndarray, n_jobs: int = 1) -> "CustomRandomForestRegressor":
        X, y = self._validate_data(X, y)

        self.X_ = X
        self.y_ = y
        self.oob_prediction_ = None
        self.oob_score_ = None

        if self.random_state is None:
            tree_seeds = [None] * self.n_trees
        else:
            master_rng = np.random.RandomState(self.random_state)
            tree_seeds = master_rng.randint(0, np.iinfo(np.int32).max, size=self.n_trees)

        def fit_one_tree(seed):
            tree_rng = np.random if seed is None else np.random.RandomState(seed)
            X_boot, y_boot, oob_mask = bootstrap_sample(X, y, rng=tree_rng)
            tree = DecisionTree(
                max_depth=self.max_depth,
                min_var=1e-7,
                subset_features=self.subset_features,
                forest_mode=self.forest_mode,
                cat_cols=self.cat_cols,
                rng=tree_rng,
            )
            tree.fit(X_boot, y_boot, depth=0)
            return tree, oob_mask

        if n_jobs == 1:
            self.trees = []
            self.oob_masks = []
            for seed in tree_seeds:
                tree, oob_mask = fit_one_tree(seed)
                self.trees.append(tree)
                self.oob_masks.append(oob_mask)
        else:
            n_jobs_eff = cpu_count() if n_jobs < 0 else n_jobs
            results = Parallel(n_jobs=n_jobs_eff)(
                delayed(fit_one_tree)(seed) for seed in tree_seeds
            )
            self.trees = [result[0] for result in results]
            self.oob_masks = [result[1] for result in results]
        self._set_oob_predictions_and_score()
        return self

    def _validate_data(self, X: np.ndarray, y: np.ndarray):
        if not isinstance(X, np.ndarray):
            X = np.array(X)
        if not isinstance(y, np.ndarray):
            y = np.array(y)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")
        if y.ndim != 1:
            raise ValueError("y must be a 1D array.")
        if X.shape[0] != y.shape[0]:
            raise ValueError("Number of samples in X and y must match.")

        return X, y

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.array(X)
        if X.ndim != 2:
            raise ValueError("X must be 2D for prediction.")
        if len(self.trees) == 0:
            raise ValueError("Random Forest has not been fitted yet.")

        preds = [tree.predict(X) for tree in self.trees]
        return np.mean(preds, axis=0)

    def feature_importances_mdi(self):
        return feature_importances_mdi(self.trees)

    def feature_importances_mda(self, n_repeats: int = 5, random_state: Optional[int] = None):
        return feature_importances_mda(
            self.trees,
            self.oob_masks,
            self.X_,
            self.y_,
            n_repeats=n_repeats,
            random_state=random_state,
            fallback_random_state=self.random_state,
        )

    def _set_oob_predictions_and_score(self) -> None:
        n_samples = self.X_.shape[0]
        oob_sum = np.zeros(n_samples, dtype=float)
        oob_count = np.zeros(n_samples, dtype=int)

        for tree, oob_mask in zip(self.trees, self.oob_masks):
            if not np.any(oob_mask):
                continue

            tree_preds = tree.predict(self.X_[oob_mask])
            oob_sum[oob_mask] += tree_preds
            oob_count[oob_mask] += 1

        oob_prediction = np.full(n_samples, np.nan, dtype=float)
        valid_mask = oob_count > 0
        if np.any(valid_mask):
            oob_prediction[valid_mask] = oob_sum[valid_mask] / oob_count[valid_mask]

        self.oob_prediction_ = oob_prediction

        if np.sum(valid_mask) >= 2:
            self.oob_score_ = r2_score(self.y_[valid_mask], oob_prediction[valid_mask])
        else:
            self.oob_score_ = np.nan
