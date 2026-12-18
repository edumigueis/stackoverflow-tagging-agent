"""System (end-to-end, black-box) test: starts the REAL API and Streamlit servers as
subprocesses and checks them over HTTP with scripts/smoke_check.py, exactly like we do for Render.

    pytest -m system
"""
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
import requests

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.system


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(url, timeout=90):
    end = time.time() + timeout
    while time.time() < end:
        try:
            if requests.get(url, timeout=2).ok:
                return
        except requests.RequestException:
            time.sleep(0.5)
    raise TimeoutError(url)


@pytest.fixture(scope="module")
def stack():
    api_port, app_port = free_port(), free_port()
    api_url, app_url = f"http://127.0.0.1:{api_port}", f"http://127.0.0.1:{app_port}"
    api = subprocess.Popen([sys.executable, "-m", "uvicorn", "tagger.api:app", "--port", str(api_port)],
                           cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    app = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "app/streamlit_app.py", "--server.port", str(app_port),
         "--server.headless", "true", "--browser.gatherUsageStats", "false"],
        cwd=ROOT, env={**os.environ, "API_URL": api_url},
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_for(f"{api_url}/health")
        wait_for(f"{app_url}/_stcore/health")
        yield api_url, app_url
    finally:
        for p in (api, app):
            p.terminate()
            p.wait(timeout=15)


def test_smoke_check_passes(stack):
    api_url, app_url = stack
    r = subprocess.run([sys.executable, "scripts/smoke_check.py", "--api", api_url, "--app", app_url],
                       cwd=ROOT, capture_output=True, text=True)
    print(r.stdout)
    assert r.returncode == 0, r.stdout


def test_user_journey_through_api(stack):
    api_url, _ = stack
    versions = requests.get(f"{api_url}/versions").json()
    assert versions["default"] in [v["version"] for v in versions["versions"]]
    r = requests.post(f"{api_url}/predict", json={"title": "Segmentation fault when freeing a pointer in C"})
    assert "c" in [t["tag"] for t in r.json()["tags"] if t["selected"]]
