"""Exploratory figures that describe the cleaned dataset."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR, TARGET_COLUMN, TOP_V_FEATURES
from src.utils import PipelineError

NORMAL_COLOR = "#3b6ea5"
FRAUD_COLOR = "#c44e52"

_style_ready = False


def setup_style() -> None:
    """Apply one consistent plot style for every figure in the project."""
    global _style_ready
    if _style_ready:
        return
    sns.set_theme(style="whitegrid", context="notebook")
    # Keep ASCII minus signs in tick labels instead of the unicode minus.
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["savefig.dpi"] = 150
    plt.rcParams["axes.titlesize"] = 12
    _style_ready = True


def save_figure(fig: plt.Figure, filename: str):
    """Write a figure into outputs/figures and report the saved path."""
    try:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        path = FIGURES_DIR / filename
        fig.savefig(path, bbox_inches="tight")
    except OSError as err:
        plt.close(fig)
        raise PipelineError(
            f"Could not write the figure {filename} into outputs/figures. "
            f"Check that the folder is writable. Details: {err}"
        ) from err
    plt.close(fig)
    print(f"Saved outputs/figures/{filename}")
    return path


def plot_class_imbalance(df: pd.DataFrame):
    """Bar chart of the class counts, annotated with counts and shares."""
    counts = df[TARGET_COLUMN].value_counts().sort_index()
    values = [int(counts.get(0, 0)), int(counts.get(1, 0))]
    total = sum(values)

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(["Normal", "Fraud"], values, color=[NORMAL_COLOR, FRAUD_COLOR])
    for bar, value in zip(bars, values):
        share = 100.0 * value / total
        ax.annotate(
            f"{value:,}\n({share:.3f}%)",
            xy=(bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontsize=11,
        )
    ax.set_ylabel("Number of transactions")
    ax.set_title("Class balance after removing duplicate rows")
    ax.set_ylim(0, max(values) * 1.15)
    return save_figure(fig, "class_imbalance.png")


def plot_amount_by_class(df: pd.DataFrame):
    """Overlaid amount histograms per class on a logarithmic axis.

    Amounts of zero exist in the data, so one is added before taking logs and
    the axis label says so. Each class is normalized to the share of its own
    transactions per bin, which keeps the two very differently sized classes
    comparable.
    """
    shifted = df["Amount"] + 1
    bins = np.logspace(0, np.log10(float(shifted.max())), 60)

    fig, ax = plt.subplots(figsize=(8, 5))
    for cls, label, color in [(0, "Normal", NORMAL_COLOR), (1, "Fraud", FRAUD_COLOR)]:
        values = shifted[df[TARGET_COLUMN] == cls]
        weights = np.full(len(values), 1.0 / len(values))
        ax.hist(
            values,
            bins=bins,
            weights=weights,
            alpha=0.55,
            color=color,
            label=label,
        )
    ax.set_xscale("log")
    ax.set_xlabel("Transaction amount plus one (log scale)")
    ax.set_ylabel("Share of transactions per bin")
    ax.set_title("Amount distribution by class")
    ax.legend()
    return save_figure(fig, "amount_by_class.png")


def cohens_d(group_a: pd.Series, group_b: pd.Series) -> float:
    """Standardized mean difference between two groups with a pooled spread."""
    n_a, n_b = len(group_a), len(group_b)
    var_a, var_b = float(group_a.var(ddof=1)), float(group_b.var(ddof=1))
    pooled = np.sqrt(((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2))
    if pooled == 0:
        return 0.0
    return float((group_a.mean() - group_b.mean()) / pooled)


def rank_v_features(df: pd.DataFrame) -> pd.DataFrame:
    """Rank the V features by how strongly they separate fraud from normal.

    Sorting uses a stable sort with the feature name as an explicit tie
    breaker, so the ranking is identical on every machine.
    """
    fraud = df[df[TARGET_COLUMN] == 1]
    normal = df[df[TARGET_COLUMN] == 0]
    rows = []
    for column in [f"V{i}" for i in range(1, 29)]:
        d = cohens_d(fraud[column], normal[column])
        rows.append({"feature": column, "d": d, "abs_d": abs(d)})
    ranked = pd.DataFrame(rows).sort_values(
        ["abs_d", "feature"], ascending=[False, True], kind="stable"
    )
    return ranked.reset_index(drop=True)


def plot_top_v_features(df: pd.DataFrame):
    """Per class histograms of the V features with the largest separation."""
    ranked = rank_v_features(df)
    top = ranked.head(TOP_V_FEATURES)

    summary = ", ".join(
        f"{row.feature} ({row.d:.2f})" for row in top.itertuples()
    )
    print(f"Strongest separating features by Cohen's d: {summary}")

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for ax, row in zip(axes.flat, top.itertuples()):
        feature = row.feature
        for cls, label, color in [
            (0, "Normal", NORMAL_COLOR),
            (1, "Fraud", FRAUD_COLOR),
        ]:
            ax.hist(
                df.loc[df[TARGET_COLUMN] == cls, feature],
                bins=50,
                density=True,
                alpha=0.55,
                color=color,
                label=label,
            )
        ax.set_title(f"{feature} (Cohen's d {row.d:.2f})")
        ax.set_xlabel(feature)
        ax.set_ylabel("Density")
    axes.flat[0].legend()
    fig.suptitle("PCA features that separate fraud from normal the most", fontsize=13)
    fig.tight_layout()
    return save_figure(fig, "top_v_features.png")


def run_eda(df: pd.DataFrame) -> list:
    """Draw the three dataset figures and return their paths."""
    setup_style()
    paths = [
        plot_class_imbalance(df),
        plot_amount_by_class(df),
        plot_top_v_features(df),
    ]
    return paths
