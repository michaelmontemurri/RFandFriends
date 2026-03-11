import numpy as np
import pytest

from randomforest import (
    CustomRandomForestRegressor,
    DecisionTree,
    bootstrap_sample,
)


def test_bootstrap_sample_replays_expected_indices_and_oob_mask():
    X = np.arange(12).reshape(6, 2)
    y = np.arange(6, dtype=float)

    np.random.seed(7)
    expected_indices = np.random.choice(len(X), size=len(X), replace=True)
    expected_oob_mask = np.ones(len(X), dtype=bool)
    expected_oob_mask[expected_indices] = False

    np.random.seed(7)
    X_boot, y_boot, oob_mask = bootstrap_sample(X, y)

    assert np.array_equal(X_boot, X[expected_indices])
    assert np.array_equal(y_boot, y[expected_indices])
    assert oob_mask.dtype == bool
    assert np.array_equal(oob_mask, expected_oob_mask)
    assert np.all(~oob_mask[expected_indices])


def test_bootstrap_sample_rejects_mismatched_lengths():
    X = np.arange(6).reshape(3, 2)
    y = np.arange(2, dtype=float)

    with pytest.raises(ValueError, match="same number of samples"):
        bootstrap_sample(X, y)


def test_classic_tree_finds_expected_numeric_split_on_toy_data():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0.0, 0.0, 10.0, 10.0])

    tree = DecisionTree(max_depth=1, subset_features=False, forest_mode="classic")
    tree.fit(X, y)

    assert tree.feature == 0
    assert tree.threshold == pytest.approx(1.5)
    assert tree.is_categorical_split is False
    assert tree.left.value == pytest.approx(0.0)
    assert tree.right.value == pytest.approx(10.0)
    assert np.array_equal(tree.predict(X), y)


def test_classic_tree_finds_expected_categorical_split_on_toy_data():
    X = np.array([[0], [0], [1], [1]], dtype=int)
    y = np.array([1.0, 1.0, 9.0, 9.0])

    tree = DecisionTree(
        max_depth=1,
        subset_features=False,
        forest_mode="classic",
        cat_cols={0},
    )
    tree.fit(X, y)

    assert tree.feature == 0
    assert tree.is_categorical_split is True
    assert tree.categories_left in ({0}, {1})
    assert np.array_equal(tree.predict(X), y)


def test_forest_predictions_are_one_dimensional_and_stable_after_fit():
    X = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [2.0, 1.0],
            [3.0, 1.0],
            [4.0, 2.0],
            [5.0, 2.0],
        ]
    )
    y = np.array([0.0, 1.0, 2.0, 2.5, 4.0, 5.0])

    model = CustomRandomForestRegressor(
        n_trees=5,
        max_depth=3,
        subset_features=False,
        forest_mode="classic",
        random_state=11,
    )
    returned = model.fit(X, y, n_jobs=1)

    preds_first = model.predict(X[:3])
    preds_second = model.predict(X[:3])

    assert returned is model
    assert preds_first.shape == (3,)
    assert np.all(np.isfinite(preds_first))
    assert np.allclose(preds_first, preds_second)


def test_random_state_makes_fit_deterministic_for_predictions_and_oob_masks():
    X = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [3.0, 1.0, 1.0],
            [4.0, 2.0, 1.0],
            [5.0, 2.0, 1.0],
            [6.0, 3.0, 2.0],
            [7.0, 3.0, 2.0],
        ]
    )
    y = np.array([0.0, 0.5, 1.0, 1.5, 3.0, 3.5, 5.0, 5.5])

    def train_once():
        model = CustomRandomForestRegressor(
            n_trees=4,
            max_depth=3,
            subset_features=True,
            forest_mode="classic",
            random_state=23,
        )
        model.fit(X, y, n_jobs=1)
        return model.predict(X), [mask.copy() for mask in model.oob_masks]

    preds_a, masks_a = train_once()
    preds_b, masks_b = train_once()

    assert np.allclose(preds_a, preds_b)
    assert len(masks_a) == len(masks_b) == 4
    for mask_a, mask_b in zip(masks_a, masks_b):
        assert np.array_equal(mask_a, mask_b)


def test_fit_tracks_one_oob_mask_per_tree_with_boolean_sample_flags():
    X = np.arange(30, dtype=float).reshape(15, 2)
    y = np.linspace(0.0, 1.0, 15)

    model = CustomRandomForestRegressor(
        n_trees=6,
        max_depth=2,
        subset_features=False,
        forest_mode="classic",
        random_state=5,
    )
    model.fit(X, y, n_jobs=1)

    assert len(model.trees) == 6
    assert len(model.oob_masks) == 6
    assert all(mask.dtype == bool for mask in model.oob_masks)
    assert all(mask.shape == (len(X),) for mask in model.oob_masks)
    assert any(np.any(mask) for mask in model.oob_masks)


def test_fit_populates_oob_prediction_and_oob_score_for_regression():
    X = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [2.0, 1.0],
            [3.0, 1.0],
            [4.0, 2.0],
            [5.0, 2.0],
            [6.0, 3.0],
            [7.0, 3.0],
        ]
    )
    y = np.array([0.0, 0.5, 1.0, 1.4, 2.2, 2.8, 4.0, 4.4])

    model = CustomRandomForestRegressor(
        n_trees=8,
        max_depth=3,
        forest_mode="classic",
        random_state=13,
    )
    model.fit(X, y, n_jobs=1)

    assert model.oob_prediction_.shape == (len(X),)
    assert np.sum(~np.isnan(model.oob_prediction_)) >= 2
    assert np.isfinite(model.oob_score_)


def test_oob_prediction_averages_only_trees_where_sample_is_out_of_bag():
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([10.0, 20.0, 30.0])

    class StubTree:
        def __init__(self, predictions):
            self.predictions = predictions

        def predict(self, subset):
            row_ids = subset[:, 0].astype(int)
            return np.array([self.predictions[row_id] for row_id in row_ids], dtype=float)

    model = CustomRandomForestRegressor(n_trees=2, random_state=0)
    model.X_ = X
    model.y_ = y
    model.trees = [
        StubTree({0: 100.0, 2: 300.0}),
        StubTree({1: 200.0, 2: 400.0}),
    ]
    model.oob_masks = [
        np.array([True, False, True]),
        np.array([False, True, True]),
    ]

    model._set_oob_predictions_and_score()

    assert np.allclose(model.oob_prediction_, np.array([100.0, 200.0, 350.0]))
    assert np.isfinite(model.oob_score_)


def test_classic_mode_defaults_to_feature_subsampling():
    model = CustomRandomForestRegressor()

    assert model.forest_mode == "classic"
    assert model.subset_features is True


def test_experimental_modes_keep_feature_subsampling_disabled_by_default():
    pure_random_model = CustomRandomForestRegressor(forest_mode="pure_random")
    totally_random_model = CustomRandomForestRegressor(forest_mode="totally_random")

    assert pure_random_model.subset_features is False
    assert totally_random_model.subset_features is False


def test_subset_features_restricts_split_search_to_sampled_columns(monkeypatch):
    X = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 2.0],
            [1.0, 0.0, 0.0, 3.0],
        ]
    )
    y = np.array([0.0, 0.0, 0.0, 10.0])

    full_tree = DecisionTree(max_depth=1, subset_features=False, forest_mode="classic")
    full_tree.fit(X, y)
    assert full_tree.feature == 3

    original_choice = np.random.choice

    def fake_choice(a, size=None, replace=True, p=None):
        if (
            isinstance(a, (int, np.integer))
            and a == X.shape[1]
            and size == int(np.sqrt(X.shape[1]))
            and replace is False
        ):
            return np.array([0, 1])
        return original_choice(a, size=size, replace=replace, p=p)

    monkeypatch.setattr(np.random, "choice", fake_choice)

    subset_tree = DecisionTree(max_depth=1, subset_features=True, forest_mode="classic")
    subset_tree.fit(X, y)

    assert subset_tree.feature == 0


def test_feature_importances_mdi_accumulates_splits_across_the_full_tree():
    X = np.array(
        [
            [0.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [1.0, 1.0],
        ]
    )
    y = np.array([0.0, 0.0, 1.0, 2.0])

    tree = DecisionTree(max_depth=2, subset_features=False, forest_mode="classic")
    tree.fit(X, y)

    assert tree.feature == 0
    assert tree.right is not None
    assert tree.right.feature == 1

    model = CustomRandomForestRegressor(n_trees=1, max_depth=2)
    model.trees = [tree]

    mdi = model.feature_importances_mdi()

    assert 0 in mdi
    assert 1 in mdi
    assert mdi[0] > mdi[1] > 0.0
    assert sum(mdi.values()) == pytest.approx(1.0)


def test_feature_importances_mda_returns_one_value_per_feature_and_is_seeded():
    X = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [3.0, 1.0, 1.0],
            [4.0, 2.0, 1.0],
            [5.0, 2.0, 1.0],
            [6.0, 3.0, 2.0],
            [7.0, 3.0, 2.0],
            [8.0, 4.0, 3.0],
            [9.0, 4.0, 3.0],
        ]
    )
    y = np.array([0.0, 0.5, 1.0, 1.2, 2.5, 2.9, 4.0, 4.5, 5.1, 5.7])

    model = CustomRandomForestRegressor(
        n_trees=5,
        max_depth=3,
        subset_features=False,
        forest_mode="classic",
        random_state=19,
    )
    model.fit(X, y, n_jobs=1)

    mda_first = model.feature_importances_mda(n_repeats=3, random_state=101)
    mda_second = model.feature_importances_mda(n_repeats=3, random_state=101)

    assert set(mda_first) == {0, 1, 2}
    assert set(mda_second) == {0, 1, 2}
    assert np.all(np.isfinite(list(mda_first.values())))
    assert mda_first == mda_second
