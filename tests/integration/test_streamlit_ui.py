"""Integration: Streamlit app + API contract. The HTTP calls of the app are routed to the real
FastAPI app (in-process), so no server needs to run."""
import pytest
import requests
import streamlit as st
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from tagger.api import app as api_app

from pathlib import Path

APP = str(Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py")


@pytest.fixture(autouse=True)
def clear_streamlit_cache():
    st.cache_data.clear()  # get_versions() is cached; keep tests independent
    yield
    st.cache_data.clear()


@pytest.fixture()
def wired(monkeypatch):
    with TestClient(api_app) as client:
        def get(url, **kw):
            return client.get(url.replace("http://localhost:8000", ""))

        def post(url, json=None, **kw):
            return client.post(url.replace("http://localhost:8000", ""), json=json)

        monkeypatch.setattr(requests, "get", get)
        monkeypatch.setattr(requests, "post", post)
        yield


def test_app_shows_prediction(wired):
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("Predicted tags" in m.value for m in at.markdown)
    assert "css" in " ".join(m.value for m in at.markdown)  # default example is a CSS question


def test_app_compare_mode_shows_every_version(wired):
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.checkbox[0].check().run()
    assert not at.exception
    assert len(at.subheader) >= 2


def test_app_handles_unreachable_api(monkeypatch):
    def boom(*a, **k):
        raise requests.ConnectionError("API down")
    monkeypatch.setattr(requests, "get", boom)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert at.error and "Cannot reach the API" in at.error[0].value
