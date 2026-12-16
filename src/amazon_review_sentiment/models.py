"""Model definitions M0-M4 (Lect 22-23, sec. 11).

Every model is returned as a scikit-learn Pipeline that takes raw text as input,
so a saved model can be used directly with `.predict(list_of_texts)`.
"""

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

MODEL_NAMES = ["dummy", "naive_bayes", "logistic_regression", "sgd_hashing", "lightgbm"]


def make_tfidf(cfg: dict) -> TfidfVectorizer:
    t = cfg["tfidf"]
    return TfidfVectorizer(
        max_features=t["max_features"],
        min_df=t["min_df"],
        max_df=t["max_df"],
        ngram_range=tuple(t["ngram_range"]),
        sublinear_tf=t.get("sublinear_tf", True),
        lowercase=True,
        dtype=np.float32,
    )


def make_classifier(name: str, cfg: dict):
    """Classifier that is applied on top of TF-IDF features (all models except sgd_hashing)."""
    m = cfg["models"][name]
    seed = cfg["project"]["random_seed"]
    if name == "dummy":
        return DummyClassifier(strategy=m["strategy"])
    if name == "naive_bayes":
        return MultinomialNB(alpha=m["alpha"])
    if name == "logistic_regression":
        return LogisticRegression(
            C=m["C"], max_iter=m["max_iter"], class_weight=m["class_weight"], random_state=seed
        )
    if name == "lightgbm":
        return Pipeline(
            [
                ("svd", TruncatedSVD(n_components=m["svd_components"], random_state=seed)),
                (
                    "lgbm",
                    LGBMClassifier(
                        n_estimators=m["n_estimators"],
                        learning_rate=m["learning_rate"],
                        num_leaves=m["num_leaves"],
                        class_weight=m["class_weight"],
                        random_state=seed,
                        n_jobs=-1,
                        verbose=-1,
                    ),
                ),
            ]
        )
    raise ValueError(f"Unknown TF-IDF model: {name}")


def make_hashing_model(cfg: dict) -> Pipeline:
    """M3: feature hashing (no vocabulary in memory) + SGD, suitable for online learning."""
    m = cfg["models"]["sgd_hashing"]
    return Pipeline(
        [
            (
                "hash",
                HashingVectorizer(
                    n_features=m["n_features"],
                    ngram_range=tuple(cfg["tfidf"]["ngram_range"]),
                    alternate_sign=False,
                    norm=None,
                ),
            ),
            ("tfidf", TfidfTransformer(sublinear_tf=True)),
            (
                "sgd",
                SGDClassifier(
                    loss="log_loss",
                    alpha=m["alpha"],
                    class_weight=m["class_weight"],
                    random_state=cfg["project"]["random_seed"],
                ),
            ),
        ]
    )
