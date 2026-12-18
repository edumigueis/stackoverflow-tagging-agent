"""Unit tests: TagModel in isolation, trained on a tiny in-memory dataset."""
import numpy as np
import pytest

from tagger.model import TagModel

LABELS = ["css", "python", "java"]
TITLES = [
    "center a div with css", "css flexbox grid layout", "style a button with css",
    "python list comprehension", "python pandas dataframe", "install python package pip",
    "java spring boot bean", "java stream filter lambda", "java null pointer exception",
]
Y = np.array([[1, 0, 0]] * 3 + [[0, 1, 0]] * 3 + [[0, 0, 1]] * 3)


@pytest.fixture(scope="module")
def model():
    return TagModel(LABELS, threshold=0.5).fit(TITLES, Y)


def test_predict_proba_shape_and_range(model):
    p = model.predict_proba(["css question", "python question"])
    assert p.shape == (2, 3)
    assert ((p >= 0) & (p <= 1)).all()


def test_predict_returns_multi_hot_with_at_least_one_tag(model):
    pred = model.predict(["completely unrelated words zzz"], threshold=0.99)
    assert pred.shape == (1, 3)
    assert pred.sum() >= 1  # top-1 is always selected


def test_predict_tags_sorted_and_top_k(model):
    tags = model.predict_tags("python pandas dataframe", top_k=2)
    assert len(tags) == 2
    assert tags[0]["tag"] == "python" and tags[0]["selected"]
    assert tags[0]["score"] >= tags[1]["score"]
    assert set(tags[0]) == {"tag", "score", "selected"}


def test_lower_threshold_selects_more_tags(model):
    low = sum(t["selected"] for t in model.predict_tags("css python java", 0.0, 3))
    high = sum(t["selected"] for t in model.predict_tags("css python java", 0.99, 3))
    assert low >= high
