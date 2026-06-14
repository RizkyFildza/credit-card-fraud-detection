"""Command line entry point for the credit card fraud detection project."""

import argparse
import sys
import time

from src.utils import PipelineError, print_section


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=(
            "Credit card fraud detection pipeline. The default run audits the "
            "raw data, removes duplicate rows, draws exploratory figures, "
            "trains supervised and unsupervised models, and writes the "
            "evaluation table and figures to the outputs folder."
        ),
    )
    parser.add_argument(
        "--skip-eda",
        action="store_true",
        help="skip the exploratory figures",
    )
    parser.add_argument(
        "--skip-eval",
        action="store_true",
        help="train the models but skip the evaluation outputs",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="score a few held out transactions and explain each score",
    )
    return parser.parse_args(argv)


def run_pipeline(skip_eda: bool, skip_eval: bool) -> None:
    from src.config import PROJECT_ROOT, RESULTS_PATH
    from src.data_loading import audit_data, load_raw_data
    from src.eda import run_eda
    from src.evaluation import evaluate_models, plot_precision_recall
    from src.models import predict_models, score_models, train_models
    from src.preprocessing import clean_data, engineer_features, split_and_scale

    start = time.perf_counter()

    print_section("Data audit")
    raw = load_raw_data()
    audit_data(raw)

    print_section("Cleaning")
    cleaned = clean_data(raw)

    figure_paths = []
    if skip_eda:
        print("\nSkipping the exploratory figures because --skip-eda is set.")
    else:
        print_section("Exploratory figures")
        figure_paths.extend(run_eda(cleaned))

    print_section("Model training")
    features = engineer_features(cleaned)
    X_train, X_test, y_train, y_test, _ = split_and_scale(features)
    models = train_models(X_train, y_train)

    if skip_eval:
        print("\nSkipping evaluation because --skip-eval is set.")
    else:
        print_section("Evaluation")
        scores = score_models(models, X_test)
        predictions = predict_models(models, X_test)
        evaluate_models(scores, predictions, y_test)
        figure_paths.append(plot_precision_recall(scores, y_test))

    print_section("Run complete")
    print(f"Total runtime: {time.perf_counter() - start:.1f} seconds")
    if not skip_eval:
        print(f"Evaluation table: {RESULTS_PATH.relative_to(PROJECT_ROOT)}")
    for path in figure_paths:
        print(f"Figure: {path.relative_to(PROJECT_ROOT)}")


def run_demo() -> None:
    import numpy as np

    from src.config import DEMO_TOP_FEATURES, SUPERVISED_THRESHOLD
    from src.data_loading import load_raw_data
    from src.models import feature_effects, train_demo_model
    from src.preprocessing import clean_data, engineer_features, split_and_scale

    def pick_positions(y: np.ndarray, probabilities: np.ndarray) -> list[int]:
        """Choose interesting test rows: for each class, the highest scored,
        a middle scored, and the lowest scored transaction. The sort key is
        the score with the row position as an explicit tie breaker, so the
        selection is identical on every machine."""
        picks: list[int] = []
        for cls in (1, 0):
            positions = np.where(y == cls)[0]
            order = np.lexsort((positions, probabilities[positions]))
            ordered = positions[order]
            for candidate in (ordered[-1], ordered[len(ordered) // 2], ordered[0]):
                value = int(candidate)
                if value not in picks:
                    picks.append(value)
        return picks

    def describe_effects(effects, base_probability: float, top_n: int) -> str:
        """Turn per feature effects into one plain language sentence."""
        friendly = {"LogAmount": "the amount", "Hour": "the hour of day"}
        ranked = effects.reindex(
            effects.abs().sort_values(ascending=False, kind="stable").index
        )
        top = ranked.head(top_n)
        if float(top.abs().iloc[0]) < 0.01:
            if base_probability >= 0.5:
                return (
                    "several features agree, so no single one changes the "
                    "verdict on its own"
                )
            return "nothing about this transaction stands out from a typical normal one"
        parts = []
        for position, (name, effect) in enumerate(top.items()):
            if abs(effect) < 0.01:
                continue
            verb = "raised" if effect > 0 else "lowered"
            if abs(effect) >= 0.2:
                strength = " strongly"
            elif abs(effect) >= 0.05:
                strength = ""
            else:
                strength = " slightly"
            noun = "the score" if position == 0 else "it"
            parts.append(f"{friendly.get(name, name)} {verb} {noun}{strength}")
        return ", ".join(parts)

    print_section("Demo: scoring held out transactions")
    print("Loading and preparing the data...")
    raw = load_raw_data()
    cleaned = clean_data(raw, verbose=False)
    features = engineer_features(cleaned, verbose=False)
    X_train, X_test, y_train, y_test, _ = split_and_scale(features, verbose=False)

    model = train_demo_model(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]
    y_test_array = y_test.to_numpy()
    picks = pick_positions(y_test_array, probabilities)
    reference = X_train.loc[y_train == 0].median()

    print(f"\nScoring {len(picks)} transactions from the held out test split.")
    print("Feature notes compare each transaction with a typical normal")
    print("transaction from the training split, one feature at a time.")

    for position in picks:
        row = X_test.iloc[[position]]
        row_label = X_test.index[position]
        actual = "fraud" if int(y_test_array[position]) == 1 else "normal"
        probability = float(probabilities[position])
        flagged = probability >= SUPERVISED_THRESHOLD
        verdict = "flagged as fraud" if flagged else "treated as normal"
        amount = float(cleaned.loc[row_label, "Amount"])
        hour = int((float(cleaned.loc[row_label, "Time"]) // 3600) % 24)

        print(f"\nTransaction {row_label} (actual label: {actual})")
        print(f"  Amount {amount:.2f}, hour of day {hour}")
        print(f"  Fraud probability {probability:.4f}, verdict: {verdict}")
        effects = feature_effects(model, row, reference)
        print(f"  Signals: {describe_effects(effects, probability, DEMO_TOP_FEATURES)}.")
        if actual == "fraud" and not flagged:
            print("  Note: this fraud slips past the default cutoff of 0.5.")
        if actual == "normal" and flagged:
            print("  Note: this would be a false alarm at the default cutoff of 0.5.")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.demo and (args.skip_eda or args.skip_eval):
        print("Note: the skip flags have no effect in demo mode.")
    try:
        if args.demo:
            run_demo()
        else:
            run_pipeline(skip_eda=args.skip_eda, skip_eval=args.skip_eval)
    except PipelineError as err:
        print(f"\nError: {err}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped early at the keyboard.", file=sys.stderr)
        return 130
    except ImportError as err:
        print(
            f"\nError: a required package is not installed ({err}). Activate "
            "your virtual environment and run: pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 1
    except MemoryError:
        print(
            "\nError: the machine ran out of memory while processing the "
            "dataset. Close other applications and try again.",
            file=sys.stderr,
        )
        return 1
    except Exception as err:
        # The pipeline should never show a raw traceback to the person running it.
        print(f"\nUnexpected error: {err}", file=sys.stderr)
        print(
            "If this keeps happening, check that data/creditcard.csv is the "
            "original Kaggle file and that the outputs folder is writable.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
