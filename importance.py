from typing import Dict, Iterable, Optional

import numpy as np
from sklearn.metrics import mean_squared_error


def _collect_tree_impurity_reduction(tree, total_importance: Dict[int, float]) -> None:
    for feat, imp_val in tree.impurity_reduction.items():
        total_importance[feat] = total_importance.get(feat, 0) + imp_val

    if tree.left is not None:
        _collect_tree_impurity_reduction(tree.left, total_importance)
    if tree.right is not None:
        _collect_tree_impurity_reduction(tree.right, total_importance)


def feature_importances_mdi(trees: Iterable[object]) -> Dict[int, float]:
    """
    MDI (Mean Decrease in Impurity)
    """
    total_importance = {}
    for tree in trees:
        _collect_tree_impurity_reduction(tree, total_importance)

    denom = sum(total_importance.values()) if total_importance else 1e-12
    for feat in total_importance:
        total_importance[feat] /= denom
    return total_importance


def feature_importances_mda(
    trees: Iterable[object],
    oob_masks: Iterable[np.ndarray],
    X: np.ndarray,
    y: np.ndarray,
    n_repeats: int = 5,
    random_state: Optional[int] = None,
    fallback_random_state: Optional[int] = None,
) -> Dict[int, float]:
    """
    MDA (Mean Decrease in Accuracy) using OOB samples.
    """
    if random_state is not None:
        rng = np.random.RandomState(random_state)
    elif fallback_random_state is not None:
        rng = np.random.RandomState(fallback_random_state)
    else:
        rng = np.random

    if len(oob_masks) == 0:
        return {}

    n_features = X.shape[1]
    importances = np.zeros(n_features)
    n_trees_with_oob = 0

    for idx, tree in enumerate(trees):
        oob_mask = oob_masks[idx]
        if not np.any(oob_mask):
            continue

        X_oob = X[oob_mask]
        y_oob = y[oob_mask]
        baseline_pred = tree.predict(X_oob)
        baseline_error = mean_squared_error(y_oob, baseline_pred)
        n_trees_with_oob += 1

        for feat in range(n_features):
            perm_errors = []
            for _ in range(n_repeats):
                X_oob_copy = np.copy(X_oob)
                rng.shuffle(X_oob_copy[:, feat])
                perm_pred = tree.predict(X_oob_copy)
                perm_errors.append(mean_squared_error(y_oob, perm_pred))

            mean_perm_error = np.mean(perm_errors)
            importances[feat] += mean_perm_error - baseline_error

    if n_trees_with_oob == 0:
        return {feat: 0.0 for feat in range(n_features)}

    importances /= n_trees_with_oob
    return {feat: val for feat, val in enumerate(importances)}
