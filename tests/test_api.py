import pytest
from fastapi.testclient import TestClient

from tagger.api import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # runs lifespan -> loads models
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["default_version"] in body["versions"]


def test_versions_have_metrics(client):
    for v in client.get("/versions").json()["versions"]:
        assert v["metrics"]["original_test"]["f1_micro"] > 0.3


def test_predict_every_version(client):
    for v in client.get("/health").json()["versions"]:
        r = client.post("/predict", json={"title": "How to center a div in CSS?", "version": v})
        assert r.status_code == 200
        tags = r.json()["tags"]
        assert any(t["selected"] for t in tags)
        assert "css" in [t["tag"] for t in tags if t["selected"]]


def test_unknown_version_and_bad_input(client):
    assert client.post("/predict", json={"title": "hello world", "version": "v999"}).status_code == 404
    assert client.post("/predict", json={"title": "x"}).status_code == 422
