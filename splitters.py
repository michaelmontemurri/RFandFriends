from typing import Any, Iterable, Optional, Set, Tuple

from itertools import combinations

import numpy as np


SplitResult = Tuple[Optional[int], Optional[float], float, bool, Optional[Set[Any]]]


def find_best_split(
    tree: Any, X: np.ndarray, y: np.ndarray, features: Iterable[int]
) -> SplitResult:
    """
    'classic' approach:
    Find the best split by checking all possible midpoints (numeric)
    or partitions (categorical) that minimize variance (MSE).
    """
    best_feat = None
    best_thr = None
    best_gain = 0.0
    is_cat_split = False
    cats_left = None

    n = len(y)
    parent_mse = np.var(y) * n

    for feat in features:
        if feat in tree.cat_cols:
            cats = np.unique(X[:, feat])
            if len(cats) == 1:
                continue

            all_subsets = []
            for r in range(1, len(cats)):
                for combo in combinations(cats, r):
                    all_subsets.append(set(combo))

            for subset in all_subsets:
                left_mask = np.isin(X[:, feat], list(subset))
                right_mask = ~left_mask
                y_left, y_right = y[left_mask], y[right_mask]
                if len(y_left) == 0 or len(y_right) == 0:
                    continue
                gain = parent_mse - (np.var(y_left) * len(y_left) + np.var(y_right) * len(y_right))
                if gain > best_gain:
                    best_gain = gain
                    best_feat = feat
                    best_thr = None
                    is_cat_split = True
                    cats_left = subset
        else:
            sorted_indices = np.argsort(X[:, feat])
            X_sorted = X[sorted_indices, feat]
            y_sorted = y[sorted_indices]
            unique_vals = np.unique(X_sorted)
            if len(unique_vals) == 1:
                continue
            midpoints = (unique_vals[:-1] + unique_vals[1:]) / 2
            for thr in midpoints:
                left_mask = X_sorted < thr
                right_mask = ~left_mask
                y_left, y_right = y_sorted[left_mask], y_sorted[right_mask]
                if len(y_left) == 0 or len(y_right) == 0:
                    continue
                gain = parent_mse - (np.var(y_left) * len(y_left) + np.var(y_right) * len(y_right))
                if gain > best_gain:
                    best_gain = gain
                    best_feat = feat
                    best_thr = thr
                    is_cat_split = False
                    cats_left = None

    return best_feat, best_thr, best_gain, is_cat_split, cats_left


def split_pure_random(
    tree: Any, X: np.ndarray, y: np.ndarray, features: Iterable[int]
) -> SplitResult:
    """
    'pure_random' approach:
      - Pick a random feature from 'features'.
      - If numeric, pick threshold ~ U(min, max).
      - If categorical, pick random subset of categories.
    """
    if len(features) == 0:
        return None, None, 0, False, None

    feat = tree.rng.choice(features)
    gain = 0.0
    is_cat_split = feat in tree.cat_cols
    cats_left = None

    if is_cat_split:
        all_cats = np.unique(X[:, feat])
        if len(all_cats) <= 1:
            return None, None, 0, False, None
        subset_size = tree.rng.randint(1, len(all_cats))
        cats_left = set(tree.rng.choice(all_cats, subset_size, replace=False))
        threshold = None
    else:
        col_vals = X[:, feat]
        min_val, max_val = np.min(col_vals), np.max(col_vals)
        if min_val == max_val:
            return None, None, 0, False, None
        threshold = tree.rng.uniform(min_val, max_val)

    return feat, threshold, gain, is_cat_split, cats_left


def split_totally_random(
    tree: Any, X: np.ndarray, y: np.ndarray, features: Iterable[int]
) -> SplitResult:
    """
    'totally_random' approach:
      - Pick ANY feature from the entire set of columns (not just 'features').
      - If numeric, pick threshold ~ U(min, max).
      - If categorical, pick random subset of categories.
    """
    all_feats = np.arange(X.shape[1])
    if len(all_feats) == 0:
        return None, None, 0, False, None

    feat = tree.rng.choice(all_feats)
    gain = 0.0
    is_cat_split = feat in tree.cat_cols
    cats_left = None

    if is_cat_split:
        all_cats = np.unique(X[:, feat])
        if len(all_cats) <= 1:
            return None, None, 0, False, None
        subset_size = tree.rng.randint(1, len(all_cats))
        cats_left = set(tree.rng.choice(all_cats, subset_size, replace=False))
        threshold = None
    else:
        col_vals = X[:, feat]
        min_val, max_val = np.min(col_vals), np.max(col_vals)
        if min_val == max_val:
            return None, None, 0, False, None
        threshold = tree.rng.uniform(min_val, max_val)

    return feat, threshold, gain, is_cat_split, cats_left


def split_centered(
    tree: Any, X: np.ndarray, y: np.ndarray, features: Iterable[int]
) -> SplitResult:
    """
    'centered' approach:
      - Choose exactly one feature from 'features' at random.
      - Threshold = (min_val + max_val) / 2 in that feature's current range.
      - Ignore improvement gain in selection (gain=0).
    """
    if len(features) == 0:
        return None, None, 0, False, None

    feat = tree.rng.choice(features)
    if feat in tree.cat_cols:
        return None, None, 0, False, None

    col_vals = X[:, feat]
    min_val, max_val = np.min(col_vals), np.max(col_vals)
    if min_val == max_val:
        return None, None, 0, False, None

    threshold = 0.5 * (min_val + max_val)
    gain = 0.0
    return feat, threshold, gain, False, None


def split_uniform(
    tree: Any, X: np.ndarray, y: np.ndarray, features: Iterable[int]
) -> SplitResult:
    """
    'uniform' approach:
      - Choose exactly one feature from 'features' at random.
      - Threshold ~ Uniform( min_val, max_val ).
      - If feature is categorical, skip or degrade to None (for simplicity).
    """
    if len(features) == 0:
        return None, None, 0, False, None

    feat = tree.rng.choice(features)
    if feat in tree.cat_cols:
        return None, None, 0, False, None

    col_vals = X[:, feat]
    min_val, max_val = np.min(col_vals), np.max(col_vals)
    if min_val == max_val:
        return None, None, 0, False, None

    threshold = tree.rng.uniform(min_val, max_val)
    gain = 0.0
    return feat, threshold, gain, False, None
