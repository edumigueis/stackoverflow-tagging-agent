"""Unit/regression tests on the saved model files: they must load and keep their quality."""
import json

import joblib
import pytest

from tagger.config import MODELS_DIR, TAGS

VERSIONS = sorted(p.name for p in MODELS_DIR.glob("v*") if (p / "model.joblib").exists())


def test_at_least_one_version_exists():
    assert VERSIONS


@pytest.mark.parametrize("version", VERSIONS)
def test_metadata_is_consistent(version):
    meta = json.loads((MODELS_DIR / version / "metadata.json").read_text("utf-8"))
    assert meta["version"] == version
    assert meta["labels"] == TAGS
    assert 0 < meta["threshold"] < 1
    assert meta["metrics"]["original_test"]["f1_micro"] > 0.5  # quality floor


@pytest.mark.parametrize("version", VERSIONS)
def test_model_loads_and_predicts(version):
    model = joblib.load(MODELS_DIR / version / "model.joblib")
    tags = model.predict_tags("Segmentation fault when freeing a pointer in C", top_k=3)
    assert len(tags) == 3
