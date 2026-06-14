"""Metrics, the comparison table, and the precision recall figure."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

from src.config import RESULTS_PATH
from src.eda import save_figure, setup_style
from src.models import BASELINE, MODEL_ORDER, MODEL_TYPES
from src.utils import PipelineError


def evaluate_models(
    scores: dict, predictions: dict, y_test: pd.Series, verbose: bool = True
) -> pd.DataFrame:
    """Build the single comparison table across all systems and save it.

    AUPRC is computed from the continuous scores, so it does not depend on
    any cutoff. Precision, recall, and F1 describe the fraud class at each
    model's stated operating point, and the confusion matrix counts are kept
    alongside them. Metrics are stored as fixed four decimal strings so the
    file reads the same everywhere.
    """
    rows = []
    for name in MODEL_ORDER:
        model_scores = scores[name]
        model_predictions = predictions[name]
        auprc = average_precision_score(y_test, model_scores)
        precision = precision_score(y_test, model_predictions, zero_division=0)
        recall = recall_score(y_test, model_predictions, zero_division=0)
        f1 = f1_score(y_test, model_predictions, zero_division=0)
        tn, fp, fn, tp = confusion_matrix(
            y_test, model_predictions, labels=[0, 1]
        ).ravel()
        rows.append(
            {
                "model": name,
                "model_type": MODEL_TYPES[name],
                "auprc": f"{auprc:.4f}",
                "precision_fraud": f"{precision:.4f}",
                "recall_fraud": f"{recall:.4f}",
                "f1_fraud": f"{f1:.4f}",
                "true_positives": int(tp),
                "false_positives": int(fp),
                "false_negatives": int(fn),
                "true_negatives": int(tn),
            }
        )

    table = pd.DataFrame(rows)
    try:
        RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(RESULTS_PATH, index=False)
    except OSError as err:
        raise PipelineError(
            "Could not write outputs/evaluation_results.csv. Check that the "
            f"outputs folder is writable. Details: {err}"
        ) from err

    if verbose:
        display = table[
            ["model", "model_type", "auprc", "precision_fraud", "recall_fraud", "f1_fraud"]
        ]
        print(display.to_string(index=False))
        print("\nConfusion matrix counts on the test split (fraud is the positive class):")
        for row in table.itertuples():
            print(
                f"  {row.model}: TP {row.true_positives:,}, "
                f"FP {row.false_positives:,}, FN {row.false_negatives:,}, "
                f"TN {row.true_negatives:,}"
            )
        print("\nSaved outputs/evaluation_results.csv")

    return table


def plot_precision_recall(scores: dict, y_test: pd.Series):
    """Precision recall curves for every system on a single figure.

    The majority class baseline scores every row the same, so its curve is
    the horizontal line at the fraud prevalence, which is also the AUPRC any
    skill free model earns.
    """
    setup_style()
    prevalence = float(np.mean(y_test))

    fig, ax = plt.subplots(figsize=(8, 6))
    for name in MODEL_ORDER:
        auprc = average_precision_score(y_test, scores[name])
        if name == BASELINE:
            ax.axhline(
                prevalence,
                color="gray",
                linestyle="--",
                linewidth=1.5,
                label=f"{name} (AUPRC {auprc:.4f})",
            )
            continue
        precision, recall, _ = precision_recall_curve(y_test, scores[name])
        ax.plot(recall, precision, linewidth=2, label=f"{name} (AUPRC {auprc:.4f})")

    ax.set_xlabel("Recall (fraud class)")
    ax.set_ylabel("Precision (fraud class)")
    ax.set_title("Precision recall curves on the test split")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper right")
    return save_figure(fig, "precision_recall_curves.png")
