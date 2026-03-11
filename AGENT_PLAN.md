1. create AGENT_PLAN.md
2. Add `random_state`, return `self` from `fit()`, and make `subset_features=True` the Random Forest default for the classic mode.
3. Split the code into modules: `forest.py`, `tree.py`, `splitters.py`, `importance.py`, `utils.py`.
4. Add a proper OOB prediction path and `oob_score_` for regression.
5. Fix MDI to aggregate impurity decreases across the full tree recursively.
6. Add type hints and docstrings that distinguish “standard RF” from experimental modes.
7. Create a `pyproject.toml`, package metadata, dependency list, and basic CI for tests.
8. Add a repeatable benchmark script comparing against sklearn on synthetic and tabular datasets.
