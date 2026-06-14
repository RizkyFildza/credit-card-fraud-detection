"""Model construction, training, scoring, and prediction."""

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.svm import OneClassSVM

from src.config import (
    HGB_MAX_ITER,
    ISOFOREST_TREES,
    LOGREG_MAX_ITER,
    OCSVM_NU,
    OCSVM_TRAIN_SAMPLE,
    RANDOM_SEED,
    SUPERVISED_THRESHOLD,
)
from src.utils import timed

BASELINE = "Majority class baseline"
LOGREG = "Logistic regression"
HGB = "Hist gradient boosting"
ISOFOREST = "Isolation Forest"
OCSVM = "One-Class SVM"

MODEL_ORDER = [BASELINE, LOGREG, HGB, ISOFOREST, OCSVM]
SUPERVISED_NAMES = {BASELINE, LOGREG, HGB}
MODEL_TYPES = {
    BASELINE: "supervised baseline",
    LOGREG: "supervised",
    HGB: "supervised",
    ISOFOREST: "unsupervised",
    OCSVM: "unsupervised",
}


def build_hgb() -> HistGradientBoostingClassifier:
    """Gradient boosting on histograms, the strongest supervised model here.

    It captures nonlinear interactions among the PCA components, trains on a
    quarter million rows in seconds, and handles the class imbalance through
    balanced class weights, all without leaving scikit-learn.
    """
    return HistGradientBoostingClassifier(
        max_iter=HGB_MAX_ITER,
        class_weight="balanced",
        early_stopping=False,
        random_state=RANDOM_SEED,
    )


def train_models(
    X_train: pd.DataFrame, y_train: pd.Series, verbose: bool = True
) -> dict:
    """Train the full model lineup and return it as a name to model mapping.

    The supervised models see the labelled training split. The anomaly
    detectors are fit on the normal training transactions only, so they learn
    what normal looks like and treat departures from it as suspicious.
    """
    models: dict = {}

    if verbose:
        print("Majority class baseline predicts the most common class for everything.")
    models[BASELINE] = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)

    with timed(f"Training {LOGREG} with balanced class weights"):
        models[LOGREG] = LogisticRegression(
            class_weight="balanced",
            max_iter=LOGREG_MAX_ITER,
            random_state=RANDOM_SEED,
        ).fit(X_train, y_train)

    with timed(f"Training {HGB} with balanced class weights"):
        models[HGB] = build_hgb().fit(X_train, y_train)

    normals = X_train.loc[y_train == 0]
    train_fraud_rate = float(y_train.mean())

    if verbose:
        print(
            f"Anomaly detectors fit on the {len(normals):,} normal training "
            "transactions only."
        )

    with timed(f"Training {ISOFOREST}"):
        models[ISOFOREST] = IsolationForest(
            n_estimators=ISOFOREST_TREES,
            contamination=train_fraud_rate,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ).fit(normals)

    sample_size = min(OCSVM_TRAIN_SAMPLE, len(normals))
    rng = np.random.default_rng(RANDOM_SEED)
    sample_positions = np.sort(
        rng.choice(len(normals), size=sample_size, replace=False)
    )
    if verbose:
        print(
            f"{OCSVM} trains on a {sample_size:,} row random sample of the "
            "normal transactions, because an RBF kernel is too slow on the "
            "full set."
        )
    with timed(f"Training {OCSVM}"):
        models[OCSVM] = OneClassSVM(
            kernel="rbf",
            gamma="scale",
            nu=OCSVM_NU,
            cache_size=500,
        ).fit(normals.iloc[sample_positions])

    return models


def fraud_scores(name: str, model, X: pd.DataFrame) -> np.ndarray:
    """Continuous scores where larger values mean more likely fraud.

    Supervised models give the predicted fraud probability. The anomaly
    detectors give a decision function where lower means more anomalous, so
    the sign is flipped.
    """
    if name in SUPERVISED_NAMES:
        return model.predict_proba(X)[:, 1]
    return -model.decision_function(X)


def fraud_predictions(name: str, model, X: pd.DataFrame) -> np.ndarray:
    """Hard fraud or normal labels at each model's operating point.

    Supervised models are cut at a probability of 0.5. The anomaly detectors
    use their built in cutoff: the Isolation Forest threshold comes from the
    training fraud rate passed as contamination, and the One-Class SVM
    threshold comes from its nu setting.
    """
    if name in SUPERVISED_NAMES:
        probabilities = model.predict_proba(X)[:, 1]
        return (probabilities >= SUPERVISED_THRESHOLD).astype(int)
    return (model.predict(X) == -1).astype(int)


def score_models(models: dict, X: pd.DataFrame) -> dict:
    """Fraud direction scores for every trained model."""
    return {name: fraud_scores(name, model, X) for name, model in models.items()}


def predict_models(models: dict, X: pd.DataFrame) -> dict:
    """Hard labels for every trained model."""
    return {name: fraud_predictions(name, model, X) for name, model in models.items()}


def train_demo_model(X_train: pd.DataFrame, y_train: pd.Series):
    """Train just the strongest supervised model for the demo."""
    with timed(f"Training the {HGB.lower()} model for the demo"):
        model = build_hgb().fit(X_train, y_train)
    return model


def feature_effects(model, row: pd.DataFrame, reference: pd.Series) -> pd.Series:
    """Measure how much each feature pushes the fraud probability for one row.

    Each feature is replaced, one at a time, by a reference value taken from
    typical normal training transactions, and the change in the predicted
    probability is recorded. Positive values mean the feature pushed the
    score toward fraud. This is a simple one feature at a time view, so it
    ignores interactions, but it gives an honest first read of the score.
    """
    base = float(model.predict_proba(row)[0, 1])
    variants = pd.concat([row] * len(row.columns), ignore_index=True)
    for position, column in enumerate(row.columns):
        variants.iloc[position, variants.columns.get_loc(column)] = reference[column]
    probabilities = model.predict_proba(variants)[:, 1]
    return pd.Series(base - probabilities, index=row.columns, name="effect")
