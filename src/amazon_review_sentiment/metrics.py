"""Evaluation metrics. Macro-F1 is the primary model-selection metric (Lect 22-23, sec. 12)."""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from .preprocess import LABEL_NAMES

LABELS = [0, 1, 2]


def compute_metrics(y_true, y_pred) -> dict:
    """Accuracy, macro-F1, weighted-F1 and per-class precision / recall / F1."""
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0),
    }
    for i, lab in enumerate(LABELS):
        name = LABEL_NAMES[lab]
        out[f"precision_{name}"] = p[i]
        out[f"recall_{name}"] = r[i]
        out[f"f1_{name}"] = f[i]
        out[f"support_{name}"] = int(s[i])
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in out.items()}


def per_group_macro_f1(df: pd.DataFrame, y_pred, group_col: str) -> pd.DataFrame:
    """Macro-F1 separately for each group (e.g. product category) to check generalization."""
    tmp = df[[group_col, "label"]].copy()
    tmp["pred"] = y_pred
    rows = []
    for g, part in tmp.groupby(group_col):
        rows.append(
            {
                group_col: g,
                "n": len(part),
                "accuracy": accuracy_score(part["label"], part["pred"]),
                "macro_f1": f1_score(
                    part["label"], part["pred"], labels=LABELS, average="macro", zero_division=0
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("macro_f1", ascending=False).reset_index(drop=True)
