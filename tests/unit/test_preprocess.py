import pandas as pd
import pytest

from amazon_review_sentiment.preprocess import build_text, clean_text, rating_to_label


@pytest.mark.parametrize("stars, label", [(1, 0), (2, 0), (3, 1), (4, 2), (5, 2)])
def test_rating_to_label(stars, label):
    assert rating_to_label(stars) == label


@pytest.mark.parametrize("bad", [0, 6, -1, None, "5"])
def test_rating_to_label_rejects_invalid(bad):
    with pytest.raises(ValueError):
        rating_to_label(bad)


def test_clean_text_keeps_negation_and_punctuation():
    assert clean_text("This product is not good!") == "This product is not good!"


def test_clean_text_removes_html_and_extra_spaces():
    assert clean_text("Great<br /><br />watch   &amp; band") == "Great watch & band"


def test_clean_text_handles_missing():
    assert clean_text(None) == ""
    assert clean_text(float("nan")) == ""


def test_build_text_combines_headline_and_body():
    df = pd.DataFrame({"review_headline": ["Five Stars", None], "review_body": ["Love it", "Broke"]})
    out = build_text(df, ["review_headline", "review_body"]).tolist()
    assert out == ["Five Stars . Love it", "Broke"]
