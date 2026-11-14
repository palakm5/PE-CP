#!/usr/bin/env python3
"""Plotting script for code audit experiment results.

Generates:
1. Recall vs. Repo Size per method (with error bars across repetitions)
2. Cost vs. Repo Size per method (with error bars across repetitions)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import statistics
import sys
from typing import Any


def load_and_aggregate_results(csv_path: Path) -> dict[str, dict[int, dict[str, list[float]]]]:
    """Load results.csv and group metrics by method and repo size."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Results CSV not found: {csv_path}")

    # structure: data[method][size][metric] = list of float values across reps
    data: dict[str, dict[int, dict[str, list[float]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            method = row.get("method", "").strip().lower()
            if not method:
                continue
            try:
                size = int(row.get("size", 0))
                recall = float(row.get("recall", 0.0))
                precision = float(row.get("precision", 0.0))
                rec_single = float(row.get("recall_single_file", 0.0))
                rec_cross = float(row.get("recall_cross_file", 0.0))
                cost = float(row.get("cost", 0.0))
                tokens = float(row.get("tokens", 0.0))
                latency = float(row.get("latency", 0.0))
            except (ValueError, TypeError):
                continue

            data[method][size]["recall"].append(recall)
            data[method][size]["precision"].append(precision)
            data[method][size]["recall_single_file"].append(rec_single)
            data[method][size]["recall_cross_file"].append(rec_cross)
            data[method][size]["cost"].append(cost)
            data[method][size]["tokens"].append(tokens)
            data[method][size]["latency"].append(latency)

    return data


def compute_stats(values: list[float]) -> tuple[float, float]:
    """Compute (mean, standard_deviation). If n < 2, std is 0.0."""
    if not values:
        return 0.0, 0.0
    mean_val = statistics.mean(values)
    std_val = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean_val, std_val


def print_summary_table(data: dict[str, dict[int, dict[str, list[float]]]]) -> None:
    """Print a readable console table of aggregated metrics."""
    print("\n" + "=" * 90)
    print(f"{'Method':<14} | {'Size':<6} | {'Reps':<4} | {'Recall (mean±std)':<18} | {'Precision':<10} | {'Cost ($)':<12} | {'Tokens':<8}")
    print("-" * 90)

    for method in sorted(data.keys()):
        for size in sorted(data[method].keys()):
            metrics = data[method][size]
            reps = len(metrics["recall"])
            r_mean, r_std = compute_stats(metrics["recall"])
            p_mean, _ = compute_stats(metrics["precision"])
            c_mean, c_std = compute_stats(metrics["cost"])
            tok_mean, _ = compute_stats(metrics["tokens"])

            print(
                f"{method:<14} | {size:<6} | {reps:<4} | "
                f"{r_mean*100:>5.1f}% ± {r_std*100:>4.1f}%   | "
                f"{p_mean*100:>8.1f}% | "
                f"${c_mean:>6.4f} ± {c_std:>5.4f} | "
                f"{int(tok_mean):>8}"
            )
    print("=" * 90 + "\n")


def generate_plots(csv_path: Path, out_dir: Path) -> tuple[Path, Path]:
    """Generate recall_vs_size.png and cost_vs_size.png plots with error bars."""
    import matplotlib.pyplot as plt

    data = load_and_aggregate_results(csv_path)
    if not data:
        print(f"Warning: No valid data found in {csv_path}", file=sys.stderr)
        return out_dir / "recall_vs_size.png", out_dir / "cost_vs_size.png"

    out_dir.mkdir(parents=True, exist_ok=True)
    print_summary_table(data)

    method_styles = {
        "rlm": {"color": "#1f77b4", "marker": "o", "label": "RLM (Recursive LM)"},
        "long_context": {"color": "#2ca02c", "marker": "s", "label": "Long Context"},
        "per_file": {"color": "#ff7f0e", "marker": "^", "label": "Per-File Review"},
        "agent": {"color": "#9467bd", "marker": "d", "label": "Agent (No Sub-queries)"},
        "bandit": {"color": "#d62728", "marker": "v", "label": "Bandit (SAST)"},
    }

    # 1. Recall vs Repo Size Plot
    plt.figure(figsize=(9, 6))
    for method in sorted(data.keys()):
        style = method_styles.get(method, {"color": None, "marker": "x", "label": method.upper()})
        sizes = sorted(data[method].keys())
        means = []
        stds = []
        for s in sizes:
            m, sd = compute_stats(data[method][s]["recall"])
            means.append(m)
            stds.append(sd)

        plt.errorbar(
            sizes,
            means,
            yerr=stds,
            label=style["label"],
            marker=style.get("marker", "o"),
            color=style.get("color"),
            linewidth=2,
            capsize=4,
            capthick=1.5,
            markersize=6,
        )

    plt.title("Audit Recall vs. Repository Size", fontsize=14, fontweight="bold", pad=12)
    plt.xlabel("Repository Size (Number of Python Files)", fontsize=11)
    plt.ylabel("Recall (TP / Ground Truth)", fontsize=11)
    plt.ylim(-0.05, 1.05)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(loc="best", frameon=True)
    plt.tight_layout()
    recall_plot_path = out_dir / "recall_vs_size.png"
    plt.savefig(recall_plot_path, dpi=300)
    plt.close()
    print(f"Saved Recall plot: {recall_plot_path}")

    # 2. Cost vs Repo Size Plot
    plt.figure(figsize=(9, 6))
    for method in sorted(data.keys()):
        style = method_styles.get(method, {"color": None, "marker": "x", "label": method.upper()})
        sizes = sorted(data[method].keys())
        means = []
        stds = []
        for s in sizes:
            m, sd = compute_stats(data[method][s]["cost"])
            means.append(m)
            stds.append(sd)

        plt.errorbar(
            sizes,
            means,
            yerr=stds,
            label=style["label"],
            marker=style.get("marker", "o"),
            color=style.get("color"),
            linewidth=2,
            capsize=4,
            capthick=1.5,
            markersize=6,
        )

    plt.title("Audit Cost ($) vs. Repository Size", fontsize=14, fontweight="bold", pad=12)
    plt.xlabel("Repository Size (Number of Python Files)", fontsize=11)
    plt.ylabel("Estimated Cost (USD)", fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(loc="best", frameon=True)
    plt.tight_layout()
    cost_plot_path = out_dir / "cost_vs_size.png"
    plt.savefig(cost_plot_path, dpi=300)
    plt.close()
    print(f"Saved Cost plot: {cost_plot_path}")

    return recall_plot_path, cost_plot_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot benchmark experiment results.")
    parser.add_argument("--csv", default="experiments/results.csv", help="Path to results.csv")
    parser.add_argument("--out-dir", default="experiments/plots", help="Directory to save generated charts")
    args = parser.parse_args()

    csv_path = Path(args.csv).resolve()
    out_dir = Path(args.out_dir).resolve()

    if not csv_path.exists():
        print(f"Error: results file '{csv_path}' does not exist.", file=sys.stderr)
        sys.exit(1)

    generate_plots(csv_path, out_dir)


if __name__ == "__main__":
    main()
