import pandas as pd
import pytest

from amazon_review_sentiment.data import get_splits, validate
from amazon_review_sentiment.metrics import compute_metrics, per_group_macro_f1


def _df(**overrides):
    base = {
        "review_id": ["a", "b", "c"],
        "product_category": ["Watches", "Watches", "Apparel"],
        "label": [0, 1, 2],
        "split": ["train", "validation", "test"],
        "review_body": ["bad", "ok", "great"],
    }
    base.update(overrides)
    return pd.DataFrame(base)


def test_validate_accepts_good_data():
    validate(_df())


def test_validate_rejects_bad_label():
    with pytest.raises(ValueError):
        validate(_df(label=[0, 1, 7]))


def test_validate_rejects_bad_split():
    with pytest.raises(ValueError):
        validate(_df(split=["train", "dev", "test"]))


def test_validate_rejects_missing_column():
    with pytest.raises(ValueError):
        validate(_df().drop(columns=["review_body"]))


def test_get_splits_partitions_rows():
    parts = get_splits(_df())
    assert sum(len(p) for p in parts.values()) == 3
    assert set(parts) == {"train", "validation", "test"}


def test_metrics_perfect_prediction():
    m = compute_metrics([0, 1, 2, 2], [0, 1, 2, 2])
    assert m["macro_f1"] == pytest.approx(1.0)
    assert m["accuracy"] == pytest.approx(1.0)
    assert m["support_positive"] == 2


def test_per_group_macro_f1_one_row_per_category():
    df = _df()
    out = per_group_macro_f1(df, df["label"].tolist(), "product_category")
    assert set(out["product_category"]) == {"Watches", "Apparel"}
