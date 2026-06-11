"""Module for creating and saving plots."""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

logger = logging.getLogger(__name__)


def save_plots(data: pd.DataFrame, output_dir: Path) -> None:
    """
    Create and save plots to the output directory.

    Args:
        data: DataFrame with features and target column
        output_dir: Directory where plots will be saved
    """
    logger.info("Creating output directory: %s", output_dir)
    output_dir.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid")

    scatter_path = output_dir / "scatterplot.png"
    logger.info("Creating scatterplot and saving to: %s", scatter_path)
    plt.figure(figsize=(9, 5))
    sns.scatterplot(
        data=data,
        x="feature_0",
        y="feature_1",
        hue="target",
        palette="Set2",
    )
    plt.title("Feature 0 vs Feature 1")
    plt.tight_layout()
    plt.savefig(scatter_path, dpi=150)
    plt.close()

    heatmap_path = output_dir / "correlation_heatmap.png"
    logger.info("Creating correlation heatmap and saving to: %s", heatmap_path)
    plt.figure(figsize=(8, 6))
    sns.heatmap(data.corr(numeric_only=True), cmap="coolwarm", center=0)
    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(heatmap_path, dpi=150)
    plt.close()

    logger.info("Plots saved successfully")
