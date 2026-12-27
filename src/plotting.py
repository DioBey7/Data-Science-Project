"""Plot style and charts used by more than one notebook."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, INK, GRID = "#257de0", "#f47230", "#666666", "#e7e7e7"


def use_style():
    """Apply the shared table and figure settings."""
    pd.set_option("display.float_format", "{:,.3f}".format)
    plt.rcParams.update({
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRID,
        "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.grid": True,
        "grid.color": GRID, "axes.axisbelow": True, "axes.titlelocation": "left", "figure.dpi": 110,
    })


def plot_intervals(ci, value, scale=1, ylabel=""):
    """One panel per group with its 90%, 95% and 99% confidence intervals."""
    groups = list(ci.groupby("group", sort=False))
    fig, axes = plt.subplots(1, len(groups), figsize=(3.4 * len(groups), 3.4), squeeze=False)
    for ax, (group, rows) in zip(axes[0], groups):
        ax.errorbar([f"{level:.0%}" for level in rows["level"]], rows[value] * scale,
                    yerr=rows["half width"] * scale, fmt="o", color=BLUE, capsize=6, linewidth=2, markersize=7)
        ax.set(title=f"{group} (n = {rows['n'].iloc[0]})", xlabel="Confidence level")
        ax.margins(x=0.25)
    axes[0, 0].set_ylabel(ylabel)
    plt.tight_layout()
    plt.show()


def plot_cv_and_test(scores, height=5):
    """Compare CV and test RMSE of every model."""
    shown = scores.iloc[::-1]
    position = np.arange(len(shown))
    fig, ax = plt.subplots(figsize=(8.5, height))
    ax.hlines(position, shown["cv_RMSE"], shown["test_RMSE"], color=GRID, linewidth=3)
    ax.scatter(shown["cv_RMSE"], position, s=60, color=BLUE, zorder=3, label="5-fold CV")
    ax.scatter(shown["test_RMSE"], position, s=60, color=ORANGE, marker="D", zorder=3, label="Test")
    ax.set_yticks(position, shown["model"])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("RMSE in USD (lower is better)")
    ax.set_title("RMSE by model", pad=28)
    ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1))
    plt.tight_layout()
    plt.show()
