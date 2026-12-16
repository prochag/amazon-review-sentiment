"""Learning curve: validation macro-F1 as a function of training-set size.

Usage:  uv run python -m amazon_review_sentiment.learning_curve
Output: reports/learning_curve.csv and reports/figures/learning_curve.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .config import load_config
from .data import get_splits, load_sample
from .train import train_models


def main() -> None:
    cfg = load_config()
    splits = get_splits(load_sample(cfg))
    train_full, valid = splits["train"], splits["validation"]
    model = cfg["learning_curve"]["model"]
    sizes = [s for s in cfg["learning_curve"]["train_sizes"] if s < len(train_full)] + [len(train_full)]

    rows = []
    for n in sizes:
        sub = train_full.sample(n, random_state=cfg["project"]["random_seed"])
        _, res = train_models(sub, valid, cfg, [model])
        rows.append({"train_size": n, **res.iloc[0].to_dict()})
    curve = pd.DataFrame(rows)
    curve.to_csv(Path(cfg["output"]["reports_dir"]) / "learning_curve.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(curve["train_size"], curve["macro_f1"], "o-", label="macro-F1")
    ax.plot(curve["train_size"], curve["f1_neutral"], "s--", label="F1 neutral")
    ax.set_xscale("log")
    ax.set_xlabel("Training reviews (log scale)")
    ax.set_ylabel("Validation score")
    ax.set_title(f"Learning curve - {model}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(Path(cfg["output"]["figures_dir"]) / "learning_curve.png", dpi=200)
    print(curve[["train_size", "macro_f1", "f1_neutral", "train_time_s"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
