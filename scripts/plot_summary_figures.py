from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def save_detector_plot(results: Path, output: Path) -> None:
    df = pd.read_csv(results / "detector_performance_pre_adjustment_test.csv")
    metrics = ["precision", "recall", "f1", "AP50", "AP50_95"]
    plot_df = df.melt(id_vars="model", value_vars=metrics, var_name="metric", value_name="value")
    plt.figure(figsize=(8, 4.5))
    sns.barplot(data=plot_df, x="metric", y="value", hue="model")
    plt.ylim(0, 1)
    plt.ylabel("score")
    plt.xlabel("")
    plt.tight_layout()
    plt.savefig(output / "detector_performance.png", dpi=600)
    plt.close()


def save_padding_plot(results: Path, output: Path) -> None:
    df = pd.read_csv(results / "reid_padding_test_summary.csv")
    plt.figure(figsize=(6.5, 4.2))
    plt.plot(df["padding_ratio"], df["localized_accuracy_after_hard_replace"], marker="o", label="accuracy after replacement")
    plt.plot(df["padding_ratio"], df["ECR_error_correction_rate"], marker="s", label="error correction rate")
    plt.plot(df["padding_ratio"], df["FCR_false_correction_rate"], marker="^", label="false correction rate")
    plt.xlabel("per-side padding ratio")
    plt.ylabel("value")
    plt.ylim(0, 1)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(output / "padding_ablation.png", dpi=600)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate compact manuscript plots from summary tables.")
    parser.add_argument("--results", default="results", type=Path)
    parser.add_argument("--output", default="figures", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    save_detector_plot(args.results, args.output)
    save_padding_plot(args.results, args.output)


if __name__ == "__main__":
    main()
