"""End-to-end test on a small synthetic fixture: train every model, check predictions."""

import numpy as np
import pandas as pd
import pytest

from amazon_review_sentiment.models import MODEL_NAMES
from amazon_review_sentiment.train import train_models

WORDS = {
    0: ["terrible", "broke", "waste", "awful", "returned", "not good"],
    1: ["okay", "average", "fine", "decent", "so so", "mixed"],
    2: ["great", "love", "excellent", "perfect", "amazing", "recommend"],
}


def _fixture(n=600, seed=0):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 3, n)
    texts = [" ".join(rng.choice(WORDS[y], 4)) + " product" for y in labels]
    return pd.DataFrame(
        {"text": texts, "label": labels, "product_category": rng.choice(["Watches", "Apparel"], n)}
    )


@pytest.fixture
def small_cfg():
    return {
        "project": {"random_seed": 42},
        "tfidf": {
            "max_features": 500,
            "min_df": 1,
            "max_df": 1.0,
            "ngram_range": [1, 2],
            "sublinear_tf": True,
        },
        "models": {
            "dummy": {"strategy": "most_frequent"},
            "naive_bayes": {"alpha": 0.5},
            "logistic_regression": {"C": 1.0, "max_iter": 200, "class_weight": "balanced"},
            "sgd_hashing": {"n_features": 1024, "alpha": 1e-4, "class_weight": "balanced"},
            "lightgbm": {
                "svd_components": 5,
                "n_estimators": 20,
                "learning_rate": 0.1,
                "num_leaves": 7,
                "class_weight": "balanced",
            },
        },
    }


def test_all_models_train_and_predict(small_cfg):
    train, valid = _fixture(600, 0), _fixture(150, 1)
    fitted, results = train_models(train, valid, small_cfg, MODEL_NAMES)

    assert set(fitted) == set(MODEL_NAMES)
    assert len(results) == len(MODEL_NAMES)
    for pipe in fitted.values():
        pred = pipe.predict(valid["text"])
        assert pred.shape == (len(valid),)
        assert set(np.unique(pred)) <= {0, 1, 2}

    # real models must beat the majority-class baseline on this easy fixture
    scores = results.set_index("model")["macro_f1"]
    assert scores["logistic_regression"] > scores["dummy"]
    assert scores["logistic_regression"] > 0.8


def test_probabilities_sum_to_one(small_cfg):
    train, valid = _fixture(600, 0), _fixture(50, 1)
    fitted, _ = train_models(train, valid, small_cfg, ["logistic_regression"])
    proba = fitted["logistic_regression"].predict_proba(valid["text"])
    assert proba.shape == (50, 3)
    assert np.allclose(proba.sum(axis=1), 1.0)
