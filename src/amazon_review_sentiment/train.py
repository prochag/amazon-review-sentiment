"""Train models M0-M4 on the train split, score them on the validation split.

Usage (from the project root):
    uv run python -m amazon_review_sentiment.train                 # all models
    uv run python -m amazon_review_sentiment.train --models logistic_regression lightgbm

Outputs:
    models/<model>.joblib                 fitted pipeline (raw text -> label)
    reports/validation_metrics.csv        one row per model
    MLflow runs in mlflow.db              params, metrics, timings
"""

import argparse
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from .config import load_config
from .data import get_splits, load_sample
from .metrics import compute_metrics
from .models import MODEL_NAMES, make_classifier, make_hashing_model, make_tfidf

try:
    import mlflow
except ImportError:  # MLflow is optional (e.g. in CI)
    mlflow = None


def train_models(train_df, valid_df, cfg: dict, model_names: list[str]):
    """Fit the requested models. TF-IDF is fitted once on the training text and shared.

    Returns (fitted_pipelines, results_dataframe).
    """
    fitted, rows = {}, []
    tfidf_names = [m for m in model_names if m != "sgd_hashing"]

    X_train_tfidf = X_valid_tfidf = vec = None
    tfidf_time = 0.0
    if tfidf_names:
        t0 = time.time()
        vec = make_tfidf(cfg)
        X_train_tfidf = vec.fit_transform(train_df["text"])
        X_valid_tfidf = vec.transform(valid_df["text"])
        tfidf_time = time.time() - t0
        print(f"TF-IDF: {X_train_tfidf.shape[1]:,} features, fitted in {tfidf_time:.1f}s")

    for name in model_names:
        print(f"\n=== Training {name} ===")
        t0 = time.time()
        if name == "sgd_hashing":
            pipe = make_hashing_model(cfg)
            pipe.fit(train_df["text"], train_df["label"])
            y_pred = pipe.predict(valid_df["text"])
        else:
            clf = make_classifier(name, cfg)
            clf.fit(X_train_tfidf, train_df["label"])
            y_pred = clf.predict(X_valid_tfidf)
            pipe = Pipeline([("tfidf", vec), ("clf", clf)])  # already fitted steps
        train_time = time.time() - t0

        metrics = compute_metrics(valid_df["label"], y_pred)
        metrics["train_time_s"] = train_time + (tfidf_time if name != "sgd_hashing" else 0.0)
        print(
            f"{name}: macro-F1 = {metrics['macro_f1']:.4f}, accuracy = {metrics['accuracy']:.4f}, "
            f"time = {metrics['train_time_s']:.1f}s"
        )
        fitted[name] = pipe
        rows.append({"model": name, **metrics})

    return fitted, pd.DataFrame(rows)


def log_to_mlflow(cfg: dict, name: str, metrics: dict, n_train: int, n_valid: int) -> None:
    if mlflow is None:
        return
    with mlflow.start_run(run_name=name):
        mlflow.log_param("model", name)
        mlflow.log_param("n_train", n_train)
        mlflow.log_param("n_validation", n_valid)
        for k, v in cfg["tfidf"].items():
            mlflow.log_param(f"tfidf_{k}", v)
        for k, v in cfg["models"].get(name, {}).items():
            mlflow.log_param(k, v)
        mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--models", nargs="+", default=MODEL_NAMES, choices=MODEL_NAMES)
    parser.add_argument("--max-train", type=int, default=None, help="optional cap for quick runs")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    df = load_sample(cfg)
    splits = get_splits(df)
    train_df, valid_df = splits["train"], splits["validation"]
    if args.max_train and len(train_df) > args.max_train:
        train_df = train_df.sample(args.max_train, random_state=cfg["project"]["random_seed"])
    print(f"Train: {len(train_df):,}  Validation: {len(valid_df):,}  Test: {len(splits['test']):,}")
    print("Train label shares:", train_df["label"].value_counts(normalize=True).round(3).to_dict())

    fitted, results = train_models(train_df, valid_df, cfg, args.models)

    models_dir = Path(cfg["output"]["models_dir"])
    reports_dir = Path(cfg["output"]["reports_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    for name, pipe in fitted.items():
        joblib.dump(pipe, models_dir / f"{name}.joblib", compress=3)

    if mlflow is not None:
        mlflow.set_tracking_uri(cfg["output"]["mlflow_uri"])
        mlflow.set_experiment(cfg["output"]["experiment"])
        for row in results.to_dict("records"):
            log_to_mlflow(cfg, row["model"], row, len(train_df), len(valid_df))

    out = reports_dir / "validation_metrics.csv"
    if out.exists():  # keep results of models trained in earlier runs
        old = pd.read_csv(out)
        results = pd.concat([old[~old["model"].isin(results["model"])], results])
    results = results.sort_values("macro_f1", ascending=False)
    results.to_csv(out, index=False)
    print("\nValidation results (sorted by macro-F1):")
    print(
        results[["model", "macro_f1", "accuracy", "f1_negative", "f1_neutral", "f1_positive", "train_time_s"]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
