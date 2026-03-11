# RFandFriends Benchmark Report

This report showcases the refactored `RFandFriends` repository with broad side-by-side benchmark sweeps across dataset size, feature count, and tree count, plus a tabular comparison on the bundled Titanic regression example.

## Benchmark Setup

- Synthetic target: nonlinear regression with additive noise and weak extra-feature signal
- Sweep dimensions: sample size, feature count, tree count
- Competitors: sklearn RandomForestRegressor and all current custom forest variants
- Metrics: RMSE, R², fit time, and custom OOB score where available
- Random seed: `42`
- Max depth: `10`

## Forest Variants

### Classic RF (`classic`)
At each node choose $m$ candidate features uniformly at random, evaluate variance reduction $\Delta = Var(y) - \sum_{c \in \{L,R\}} \frac{n_c}{n} Var(y_c)$, and split on the feature-threshold pair with maximal $\Delta$.

### Pure Random (`pure_random`)
Choose one candidate feature uniformly from the current feature subset, then choose a threshold $t \sim \mathcal{U}(\min x_j, \max x_j)$ or a random category subset, without optimizing impurity.

### Totally Random (`totally_random`)
Choose a feature uniformly from all coordinates and then choose a random threshold or category subset, ignoring impurity and ignoring feature subsampling.

### Centered (`centered`)
Choose one feature uniformly and split at the midpoint $t = (\min x_j + \max x_j)/2$ of the feature range at the current node.

### Uniform (`uniform`)
Choose one feature uniformly and sample the threshold $t \sim \mathcal{U}(\min x_j, \max x_j)$ inside the current node's range.

### PURF (`purf`)
In this implementation PURF reuses the same one-feature uniform split rule as `uniform`; the label is kept to support literature comparisons.


## Headline Results

- Best RMSE on sample-size sweep: **sklearn RF** (3.8317)
- Best RMSE on feature-count sweep: **sklearn RF** (3.4501)
- Best RMSE on tree-count sweep: **sklearn RF** (3.4501)
- Best RMSE on Titanic comparison: **Classic RF** (12.0032)
- Fastest fit on sample-size sweep: **sklearn RF** (0.0688s)
- Fastest fit on feature-count sweep: **sklearn RF** (0.1354s)
- Fastest fit on tree-count sweep: **sklearn RF** (0.0142s)
- Fastest fit on Titanic comparison: **sklearn RF** (0.0690s)

## Visual Summary

![RMSE vs Dataset Size](output/rmse_vs_dataset_size.png)

![Training Time vs Dataset Size](output/runtime_vs_dataset_size.png)

![RMSE vs Feature Count](output/rmse_vs_feature_count.png)

![Training Time vs Feature Count](output/runtime_vs_feature_count.png)

![RMSE vs Tree Count](output/rmse_vs_tree_count.png)

![Training Time vs Tree Count](output/runtime_vs_tree_count.png)

![Titanic Variant Comparison](output/titanic_variant_comparison.png)

## Synthetic Sample-Size Sweep

| variant_label   |   sweep_value |    rmse |     r2 |   fit_seconds |   oob_score |
|:----------------|--------------:|--------:|-------:|--------------:|------------:|
| sklearn RF      |           100 |  5.8334 | 0.9505 |        0.0688 |    nan      |
| Classic RF      |           100 | 12.3466 | 0.7781 |        1.6573 |      0.7730 |
| Pure Random     |           100 | 17.7084 | 0.5436 |        0.2095 |      0.5812 |
| Totally Random  |           100 | 17.7084 | 0.5436 |        0.2106 |      0.5812 |
| Centered        |           100 | 17.9258 | 0.5323 |        0.2258 |      0.4848 |
| Uniform         |           100 | 17.7084 | 0.5436 |        0.2075 |      0.5812 |
| PURF            |           100 | 17.7084 | 0.5436 |        0.2299 |      0.5812 |
| sklearn RF      |           300 |  4.9159 | 0.9652 |        0.1046 |    nan      |
| Classic RF      |           300 |  8.4367 | 0.8974 |        6.1420 |      0.8737 |
| Pure Random     |           300 | 15.7851 | 0.6409 |        0.5485 |      0.6180 |
| Totally Random  |           300 | 15.7851 | 0.6409 |        0.5664 |      0.6180 |
| Centered        |           300 | 16.7048 | 0.5978 |        0.6571 |      0.5227 |
| Uniform         |           300 | 15.7851 | 0.6409 |        0.6518 |      0.6180 |
| PURF            |           300 | 15.7851 | 0.6409 |        0.5492 |      0.6180 |
| sklearn RF      |           800 |  3.8317 | 0.9779 |        0.1959 |    nan      |
| Classic RF      |           800 |  6.2786 | 0.9407 |       17.5103 |      0.9370 |
| Pure Random     |           800 | 14.6200 | 0.6783 |        1.2039 |      0.6764 |
| Totally Random  |           800 | 14.6200 | 0.6783 |        1.3681 |      0.6764 |
| Centered        |           800 | 14.5021 | 0.6835 |        1.7386 |      0.6573 |
| Uniform         |           800 | 14.6200 | 0.6783 |        1.1915 |      0.6764 |
| PURF            |           800 | 14.6200 | 0.6783 |        1.2312 |      0.6764 |

## Synthetic Feature-Count Sweep

| variant_label   |   sweep_value |    rmse |     r2 |   fit_seconds |   oob_score |
|:----------------|--------------:|--------:|-------:|--------------:|------------:|
| sklearn RF      |             5 |  3.4501 | 0.9844 |        0.1354 |    nan      |
| Classic RF      |             5 |  7.3630 | 0.9289 |       11.4354 |      0.9115 |
| Pure Random     |             5 | 16.3261 | 0.6505 |        0.8789 |      0.6323 |
| Totally Random  |             5 | 16.3261 | 0.6505 |        0.8778 |      0.6323 |
| Centered        |             5 | 16.5352 | 0.6415 |        1.2268 |      0.6199 |
| Uniform         |             5 | 16.3261 | 0.6505 |        1.0588 |      0.6323 |
| PURF            |             5 | 16.3261 | 0.6505 |        0.9695 |      0.6323 |
| sklearn RF      |            10 |  4.7317 | 0.9640 |        0.2149 |    nan      |
| Classic RF      |            10 | 10.5251 | 0.8218 |       16.8400 |      0.8354 |
| Pure Random     |            10 | 19.5740 | 0.3838 |        0.8880 |      0.3746 |
| Totally Random  |            10 | 19.5740 | 0.3838 |        0.8840 |      0.3746 |
| Centered        |            10 | 20.6647 | 0.3132 |        1.1669 |      0.3645 |
| Uniform         |            10 | 19.5740 | 0.3838 |        0.8548 |      0.3746 |
| PURF            |            10 | 19.5740 | 0.3838 |        0.8163 |      0.3746 |
| sklearn RF      |            25 |  6.3972 | 0.9488 |        0.3899 |    nan      |
| Classic RF      |            25 | 16.5839 | 0.6559 |       25.8324 |      0.6571 |
| Pure Random     |            25 | 26.0157 | 0.1533 |        0.7710 |      0.1049 |
| Totally Random  |            25 | 26.0157 | 0.1533 |        0.7909 |      0.1049 |
| Centered        |            25 | 26.7100 | 0.1075 |        1.0566 |      0.1170 |
| Uniform         |            25 | 26.0157 | 0.1533 |        0.8176 |      0.1049 |
| PURF            |            25 | 26.0157 | 0.1533 |        0.8048 |      0.1049 |

## Synthetic Tree-Count Sweep

| variant_label   |   sweep_value |    rmse |     r2 |   fit_seconds |   oob_score |
|:----------------|--------------:|--------:|-------:|--------------:|------------:|
| sklearn RF      |            10 |  4.3406 | 0.9753 |        0.0142 |    nan      |
| Classic RF      |            10 |  8.7900 | 0.8987 |        1.0187 |      0.8052 |
| Pure Random     |            10 | 17.2710 | 0.6088 |        0.0739 |      0.4299 |
| Totally Random  |            10 | 17.2710 | 0.6088 |        0.0740 |      0.4299 |
| Centered        |            10 | 18.3826 | 0.5569 |        0.0966 |      0.3192 |
| Uniform         |            10 | 17.2710 | 0.6088 |        0.1015 |      0.4299 |
| PURF            |            10 | 17.2710 | 0.6088 |        0.0753 |      0.4299 |
| sklearn RF      |            50 |  3.5269 | 0.9837 |        0.0663 |    nan      |
| Classic RF      |            50 |  7.6167 | 0.9239 |        5.1343 |      0.9029 |
| Pure Random     |            50 | 16.1818 | 0.6566 |        0.4001 |      0.6191 |
| Totally Random  |            50 | 16.1818 | 0.6566 |        0.3863 |      0.6191 |
| Centered        |            50 | 16.4571 | 0.6448 |        0.5482 |      0.6049 |
| Uniform         |            50 | 16.1818 | 0.6566 |        0.4148 |      0.6191 |
| PURF            |            50 | 16.1818 | 0.6566 |        0.3735 |      0.6191 |
| sklearn RF      |           100 |  3.4501 | 0.9844 |        0.1326 |    nan      |
| Classic RF      |           100 |  7.3630 | 0.9289 |       11.5996 |      0.9115 |
| Pure Random     |           100 | 16.3261 | 0.6505 |        0.8696 |      0.6323 |
| Totally Random  |           100 | 16.3261 | 0.6505 |        0.9533 |      0.6323 |
| Centered        |           100 | 16.5352 | 0.6415 |        1.6584 |      0.6199 |
| Uniform         |           100 | 16.3261 | 0.6505 |        1.1467 |      0.6323 |
| PURF            |           100 | 16.3261 | 0.6505 |        1.0300 |      0.6323 |

## Titanic Variant Comparison

| variant_label   |    rmse |     r2 |   fit_seconds |   oob_score |
|:----------------|--------:|-------:|--------------:|------------:|
| sklearn RF      | 12.2809 | 0.1865 |        0.0690 |    nan      |
| Classic RF      | 12.0032 | 0.2229 |        0.4537 |      0.2827 |
| Pure Random     | 12.2186 | 0.1948 |        0.1050 |      0.2025 |
| Totally Random  | 12.2186 | 0.1948 |        0.1066 |      0.2025 |
| Centered        | 12.0529 | 0.2165 |        0.1393 |      0.2317 |
| Uniform         | 12.2186 | 0.1948 |        0.1051 |      0.2025 |
| PURF            | 12.2186 | 0.1948 |        0.1037 |      0.2025 |

## Interpretation

- The classic custom forest is the main apples-to-apples comparison against sklearn RF because both optimize impurity-based splits under bagging.
- The random-split variants trade predictive accuracy for simpler split selection and usually lower per-node search cost.
- On these fully numeric benchmark datasets, `pure_random`, `totally_random`, `uniform`, and `purf` collapse to nearly identical behavior because they all reduce to random feature plus random threshold splitting under the current implementation defaults.
- The sweep plots make the portfolio story clearer than the old notebook: they show where the from-scratch implementation is competitive, where sklearn remains materially faster, and how the experimental variants behave as controlled ablations.
