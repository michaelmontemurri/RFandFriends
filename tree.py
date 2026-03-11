import numpy as np

from splitters import (
    find_best_split,
    split_centered,
    split_pure_random,
    split_totally_random,
    split_uniform,
)


class DecisionTree:
    """
    A Decision Tree extended with multiple "forest_mode" options, including:
      - "classic": Standard variance-minimizing splits (Breiman).
      - "pure_random": Random thresholds for numeric; random subsets for categorical.
      - "totally_random": Random feature + random threshold, ignoring impurity.
      - "centered": Split at the midpoint of the chosen feature's current range.
      - "uniform": Split at a random point in the chosen feature's current range.
      - "purf": Same as 'uniform' for p=1, but labeled distinctly if needed.
    """

    def __init__(
        self,
        max_depth=10,
        min_var=1e-7,
        subset_features=False,
        forest_mode="classic",
        cat_cols=None,
        rng=None,
    ):
        self.max_depth = max_depth
        self.min_var = min_var
        self.subset_features = subset_features
        self.forest_mode = forest_mode.lower()
        self.cat_cols = set(cat_cols) if cat_cols else set()
        self.rng = np.random if rng is None else rng

        self.left = None
        self.right = None
        self.feature = None
        self.threshold = None
        self.categories_left = None
        self.is_categorical_split = False
        self.value = None
        self.impurity_reduction = {}

    def fit(self, X, y, depth=0):
        if X.shape[0] == 0:
            self.value = np.nan
            return

        if len(set(y)) <= 1 or np.var(y) < self.min_var or depth >= self.max_depth:
            self.value = np.mean(y) if len(y) > 0 else np.nan
            return

        if self.subset_features:
            n_features = X.shape[1]
            features = self.rng.choice(n_features, int(np.sqrt(n_features)), replace=False)
        else:
            features = np.arange(X.shape[1])

        if self.forest_mode == "classic":
            feature, threshold, best_gain, is_cat_split, cats_left = find_best_split(
                self, X, y, features
            )
        elif self.forest_mode == "pure_random":
            feature, threshold, best_gain, is_cat_split, cats_left = split_pure_random(
                self, X, y, features
            )
        elif self.forest_mode == "totally_random":
            feature, threshold, best_gain, is_cat_split, cats_left = split_totally_random(
                self, X, y, features
            )
        elif self.forest_mode == "centered":
            feature, threshold, best_gain, is_cat_split, cats_left = split_centered(
                self, X, y, features
            )
        elif self.forest_mode == "uniform":
            feature, threshold, best_gain, is_cat_split, cats_left = split_uniform(
                self, X, y, features
            )
        elif self.forest_mode == "purf":
            feature, threshold, best_gain, is_cat_split, cats_left = split_uniform(
                self, X, y, features
            )
        else:
            raise ValueError(f"Unknown forest_mode: {self.forest_mode}")

        if feature is None:
            self.value = np.mean(y)
            return

        self.impurity_reduction[feature] = self.impurity_reduction.get(feature, 0) + best_gain
        self.feature = feature
        self.threshold = threshold
        self.is_categorical_split = is_cat_split
        self.categories_left = cats_left

        if is_cat_split:
            left_mask = np.isin(X[:, feature], list(cats_left))
            right_mask = ~left_mask
        else:
            left_mask = X[:, feature] < threshold
            right_mask = ~left_mask

        self.left = DecisionTree(
            max_depth=self.max_depth,
            min_var=self.min_var,
            subset_features=self.subset_features,
            forest_mode=self.forest_mode,
            cat_cols=self.cat_cols,
            rng=self.rng,
        )
        self.left.fit(X[left_mask], y[left_mask], depth + 1)

        self.right = DecisionTree(
            max_depth=self.max_depth,
            min_var=self.min_var,
            subset_features=self.subset_features,
            forest_mode=self.forest_mode,
            cat_cols=self.cat_cols,
            rng=self.rng,
        )
        self.right.fit(X[right_mask], y[right_mask], depth + 1)

    def predict(self, X):
        return np.array([self._predict_row(row) for row in X])

    def _predict_row(self, row):
        if self.value is not None:
            return self.value

        if self.is_categorical_split:
            return (
                self.left._predict_row(row)
                if row[self.feature] in self.categories_left
                else self.right._predict_row(row)
            )

        if row[self.feature] < self.threshold:
            return self.left._predict_row(row)
        return self.right._predict_row(row)
