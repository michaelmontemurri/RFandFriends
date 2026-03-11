import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO_ROOT / "benchmarks" / "output"
RESULTS_PATH = OUTPUT_DIR / "benchmark_results.json"


PALETTE = {
    "sklearn RF": "#1f2d3d",
    "Classic RF": "#005f73",
    "Pure Random": "#0a9396",
    "Totally Random": "#94d2bd",
    "Centered": "#ee9b00",
    "Uniform": "#ca6702",
    "PURF": "#bb3e03",
}


def load_results():
    payload = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    frame = pd.DataFrame(payload["results"])
    return payload, frame


def style_axes(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.grid(True, alpha=0.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_sweep(frame, dataset, metric, ylabel, filename):
    subset = frame[frame["dataset"] == dataset].copy()
    fig, ax = plt.subplots(figsize=(9, 5.5))

    for label, group in subset.groupby("variant_label"):
        group = group.sort_values("sweep_value")
        ax.plot(
            group["sweep_value"],
            group[metric],
            marker="o",
            linewidth=2.2,
            label=label,
            color=PALETTE.get(label),
        )

    title_lookup = {
        "synthetic_size_sweep": "RMSE vs Dataset Size",
        "synthetic_feature_sweep": "RMSE vs Feature Count",
        "synthetic_tree_sweep": "RMSE vs Tree Count",
    }
    xlabel_lookup = {
        "synthetic_size_sweep": "Number of Samples",
        "synthetic_feature_sweep": "Number of Features",
        "synthetic_tree_sweep": "Number of Trees",
    }
    style_axes(ax, title_lookup[dataset], xlabel_lookup[dataset], ylabel)
    ax.legend(ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=180)
    plt.close(fig)


def plot_runtime_sweep(frame, dataset, filename):
    subset = frame[frame["dataset"] == dataset].copy()
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for label, group in subset.groupby("variant_label"):
        group = group.sort_values("sweep_value")
        ax.plot(
            group["sweep_value"],
            group["fit_seconds"],
            marker="o",
            linewidth=2.2,
            label=label,
            color=PALETTE.get(label),
        )

    title_lookup = {
        "synthetic_size_sweep": "Training Time vs Dataset Size",
        "synthetic_feature_sweep": "Training Time vs Feature Count",
        "synthetic_tree_sweep": "Training Time vs Tree Count",
    }
    xlabel_lookup = {
        "synthetic_size_sweep": "Number of Samples",
        "synthetic_feature_sweep": "Number of Features",
        "synthetic_tree_sweep": "Number of Trees",
    }
    style_axes(ax, title_lookup[dataset], xlabel_lookup[dataset], "Fit Time (s)")
    ax.legend(ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=180)
    plt.close(fig)


def plot_titanic_variants(frame, filename):
    subset = frame[frame["dataset"] == "titanic_variant_comparison"].copy()
    subset = subset.sort_values("rmse")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    colors = [PALETTE.get(label) for label in subset["variant_label"]]

    axes[0].barh(subset["variant_label"], subset["rmse"], color=colors)
    style_axes(axes[0], "Titanic Age RMSE", "RMSE", "")

    axes[1].barh(subset["variant_label"], subset["fit_seconds"], color=colors)
    style_axes(axes[1], "Titanic Fit Time", "Fit Time (s)", "")

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=180)
    plt.close(fig)


def metric_table(frame, dataset, columns):
    subset = frame[frame["dataset"] == dataset][columns].copy()
    return subset.to_markdown(index=False, floatfmt=".4f")


def build_report(payload, frame):
    best = payload["summary"]["best_rmse_by_dataset"]
    fastest = payload["summary"]["fastest_fit_by_dataset"]

    definitions_lines = []
    for item in payload["variant_definitions"]:
        definitions_lines.append(f"### {item['variant']} (`{item['code']}`)")
        definitions_lines.append(item["math"])
        definitions_lines.append("")

    report = f"""# RFandFriends Benchmark Report

This report showcases the refactored `RFandFriends` repository with broad side-by-side benchmark sweeps across dataset size, feature count, and tree count, plus a tabular comparison on the bundled Titanic regression example.

## Benchmark Setup

- Synthetic target: nonlinear regression with additive noise and weak extra-feature signal
- Sweep dimensions: sample size, feature count, tree count
- Competitors: sklearn RandomForestRegressor and all current custom forest variants
- Metrics: RMSE, R², fit time, and custom OOB score where available
- Random seed: `{payload["config"]["random_state"]}`
- Max depth: `{payload["config"]["max_depth"]}`

## Forest Variants

{chr(10).join(definitions_lines)}

## Headline Results

- Best RMSE on sample-size sweep: **{best["synthetic_size_sweep"]["variant_label"]}** ({best["synthetic_size_sweep"]["rmse"]:.4f})
- Best RMSE on feature-count sweep: **{best["synthetic_feature_sweep"]["variant_label"]}** ({best["synthetic_feature_sweep"]["rmse"]:.4f})
- Best RMSE on tree-count sweep: **{best["synthetic_tree_sweep"]["variant_label"]}** ({best["synthetic_tree_sweep"]["rmse"]:.4f})
- Best RMSE on Titanic comparison: **{best["titanic_variant_comparison"]["variant_label"]}** ({best["titanic_variant_comparison"]["rmse"]:.4f})
- Fastest fit on sample-size sweep: **{fastest["synthetic_size_sweep"]["variant_label"]}** ({fastest["synthetic_size_sweep"]["fit_seconds"]:.4f}s)
- Fastest fit on feature-count sweep: **{fastest["synthetic_feature_sweep"]["variant_label"]}** ({fastest["synthetic_feature_sweep"]["fit_seconds"]:.4f}s)
- Fastest fit on tree-count sweep: **{fastest["synthetic_tree_sweep"]["variant_label"]}** ({fastest["synthetic_tree_sweep"]["fit_seconds"]:.4f}s)
- Fastest fit on Titanic comparison: **{fastest["titanic_variant_comparison"]["variant_label"]}** ({fastest["titanic_variant_comparison"]["fit_seconds"]:.4f}s)

## Visual Summary

![RMSE vs Dataset Size](output/rmse_vs_dataset_size.png)

![Training Time vs Dataset Size](output/runtime_vs_dataset_size.png)

![RMSE vs Feature Count](output/rmse_vs_feature_count.png)

![Training Time vs Feature Count](output/runtime_vs_feature_count.png)

![RMSE vs Tree Count](output/rmse_vs_tree_count.png)

![Training Time vs Tree Count](output/runtime_vs_tree_count.png)

![Titanic Variant Comparison](output/titanic_variant_comparison.png)

## Synthetic Sample-Size Sweep

{metric_table(frame, "synthetic_size_sweep", ["variant_label", "sweep_value", "rmse", "r2", "fit_seconds", "oob_score"])}

## Synthetic Feature-Count Sweep

{metric_table(frame, "synthetic_feature_sweep", ["variant_label", "sweep_value", "rmse", "r2", "fit_seconds", "oob_score"])}

## Synthetic Tree-Count Sweep

{metric_table(frame, "synthetic_tree_sweep", ["variant_label", "sweep_value", "rmse", "r2", "fit_seconds", "oob_score"])}

## Titanic Variant Comparison

{metric_table(frame, "titanic_variant_comparison", ["variant_label", "rmse", "r2", "fit_seconds", "oob_score"])}

## Interpretation

- The classic custom forest is the main apples-to-apples comparison against sklearn RF because both optimize impurity-based splits under bagging.
- The random-split variants trade predictive accuracy for simpler split selection and usually lower per-node search cost.
- On these fully numeric benchmark datasets, `pure_random`, `totally_random`, `uniform`, and `purf` collapse to nearly identical behavior because they all reduce to random feature plus random threshold splitting under the current implementation defaults.
- The sweep plots make the portfolio story clearer than the old notebook: they show where the from-scratch implementation is competitive, where sklearn remains materially faster, and how the experimental variants behave as controlled ablations.
"""
    return report


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    payload, frame = load_results()

    plot_sweep(frame, "synthetic_size_sweep", "rmse", "RMSE", "rmse_vs_dataset_size.png")
    plot_runtime_sweep(frame, "synthetic_size_sweep", "runtime_vs_dataset_size.png")
    plot_sweep(frame, "synthetic_feature_sweep", "rmse", "RMSE", "rmse_vs_feature_count.png")
    plot_runtime_sweep(frame, "synthetic_feature_sweep", "runtime_vs_feature_count.png")
    plot_sweep(frame, "synthetic_tree_sweep", "rmse", "RMSE", "rmse_vs_tree_count.png")
    plot_runtime_sweep(frame, "synthetic_tree_sweep", "runtime_vs_tree_count.png")
    plot_titanic_variants(frame, "titanic_variant_comparison.png")

    report = build_report(payload, frame)
    report_path = OUTPUT_DIR / "BENCHMARK_REPORT.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"Wrote report to {report_path}")


if __name__ == "__main__":
    main()
