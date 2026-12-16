"""Evaluate trained models on the held-out TEST split.

Usage (from the project root):
    uv run python -m amazon_review_sentiment.evaluate --model logistic_regression
    uv run python -m amazon_review_sentiment.evaluate --model all

Outputs (per model):
    reports/test_report_<model>.txt               classification report + macro-F1
    reports/test_per_category_<model>.csv         macro-F1 per product category
    reports/figures/confusion_matrix_<model>.png  normalized confusion matrix
and, with --model all:
    reports/test_model_comparison.csv
"""

import argparse
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

from .config import load_config
from .data import get_splits, load_sample
from .metrics import LABELS, compute_metrics, per_group_macro_f1
from .models import MODEL_NAMES
from .preprocess import LABEL_NAMES


def evaluate_model(name: str, test_df: pd.DataFrame, cfg: dict) -> dict:
    reports = Path(cfg["output"]["reports_dir"])
    figures = Path(cfg["output"]["figures_dir"])
    figures.mkdir(parents=True, exist_ok=True)

    pipe = joblib.load(Path(cfg["output"]["models_dir"]) / f"{name}.joblib")
    t0 = time.time()
    y_pred = pipe.predict(test_df["text"])
    pred_time = time.time() - t0

    metrics = compute_metrics(test_df["label"], y_pred)
    metrics["predict_time_s"] = pred_time

    target_names = [LABEL_NAMES[i] for i in LABELS]
    report = classification_report(
        test_df["label"], y_pred, labels=LABELS, target_names=target_names, digits=4, zero_division=0
    )
    text = f"Model: {name}\nTest reviews: {len(test_df):,}\nMacro-F1: {metrics['macro_f1']:.4f}\n\n{report}"
    (reports / f"test_report_{name}.txt").write_text(text)
    print(text)

    by_cat = per_group_macro_f1(test_df, y_pred, cfg["data"]["group_column"])
    by_cat.to_csv(reports / f"test_per_category_{name}.csv", index=False)
    print("Macro-F1 by product category:\n", by_cat.round(4).to_string(index=False))

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        test_df["label"],
        y_pred,
        labels=LABELS,
        display_labels=target_names,
        normalize="true",
        values_format=".2f",
        cmap="Blues",
        ax=ax,
        colorbar=False,
    )
    ax.set_title(f"{name} - test set (row-normalized)")
    fig.tight_layout()
    fig.savefig(figures / f"confusion_matrix_{name}.png", dpi=200)
    plt.close(fig)
    return {"model": name, **metrics}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--model", default="all", choices=MODEL_NAMES + ["all"])
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    test_df = get_splits(load_sample(cfg))["test"]
    models_dir = Path(cfg["output"]["models_dir"])

    names = MODEL_NAMES if args.model == "all" else [args.model]
    names = [n for n in names if (models_dir / f"{n}.joblib").exists()]
    if not names:
        raise SystemExit("No trained models found - run amazon_review_sentiment.train first.")

    rows = [evaluate_model(n, test_df, cfg) for n in names]
    if args.model == "all":
        table = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
        out = Path(cfg["output"]["reports_dir"]) / "test_model_comparison.csv"
        table.to_csv(out, index=False)
        print("\nTEST comparison (sorted by macro-F1):")
        print(
            table[["model", "macro_f1", "accuracy", "f1_negative", "f1_neutral", "f1_positive"]]
            .round(4)
            .to_string(index=False)
        )


if __name__ == "__main__":
    main()
