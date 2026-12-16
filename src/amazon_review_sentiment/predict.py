"""Command-line prediction with a trained model.

Usage:
    uv run python -m amazon_review_sentiment.predict "This watch stopped working after a week"
    uv run python -m amazon_review_sentiment.predict --model lightgbm "Great game, love it!"
"""

import argparse
from pathlib import Path

import joblib

from .preprocess import LABEL_NAMES, clean_text


def predict(texts: list[str], model: str = "logistic_regression", models_dir: str = "models"):
    pipe = joblib.load(Path(models_dir) / f"{model}.joblib")
    cleaned = [clean_text(t) for t in texts]
    labels = pipe.predict(cleaned)
    probs = pipe.predict_proba(cleaned) if hasattr(pipe, "predict_proba") else None
    return labels, probs


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("texts", nargs="+")
    parser.add_argument("--model", default="logistic_regression")
    args = parser.parse_args(argv)
    labels, probs = predict(args.texts, args.model)
    for i, (text, lab) in enumerate(zip(args.texts, labels)):
        extra = "" if probs is None else "  probs=" + ", ".join(f"{p:.2f}" for p in probs[i])
        print(f"[{LABEL_NAMES[int(lab)]}]{extra}  {text}")


if __name__ == "__main__":
    main()
