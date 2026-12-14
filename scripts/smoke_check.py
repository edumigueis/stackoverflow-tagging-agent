"""Smoke-check a running API and/or Streamlit app (local or deployed).

    python scripts/smoke_check.py --api http://localhost:8000 --app http://localhost:8501
    python scripts/smoke_check.py --api https://tagger-api.onrender.com

Exits with code 1 if any check fails.
"""
import argparse
import sys

import requests

TIMEOUT = 120  # free Render services sleep and need time to wake up
failures = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"[{'OK' if ok else 'FAIL'}] {name} {detail}")


def check_api(url):
    r = requests.get(f"{url}/health", timeout=TIMEOUT)
    check("GET /health", r.ok and r.json().get("status") == "ok", str(r.json() if r.ok else r.status_code))
    versions = requests.get(f"{url}/versions", timeout=TIMEOUT).json()["versions"]
    check("GET /versions", len(versions) >= 1, ", ".join(
        f"{v['version']}({v['n_train_posts']} posts, F1 {v['metrics']['original_test']['f1_micro']})"
        for v in versions))
    for v in versions:
        r = requests.post(f"{url}/predict", timeout=TIMEOUT, json={
            "title": "How to center a div in CSS?", "version": v["version"]})
        tags = [t["tag"] for t in r.json()["tags"] if t["selected"]] if r.ok else []
        check(f"POST /predict ({v['version']})", r.ok and "css" in tags, f"-> {tags}")
    r = requests.post(f"{url}/predict", timeout=TIMEOUT, json={"title": "x", "version": "v999"})
    check("invalid input rejected", r.status_code in (404, 422), f"(status {r.status_code})")


def check_app(url):
    r = requests.get(f"{url}/_stcore/health", timeout=TIMEOUT)
    check("Streamlit health", r.ok and r.text.strip() == "ok", r.text.strip())
    r = requests.get(url, timeout=TIMEOUT)
    check("Streamlit serves page", r.ok)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--api")
    ap.add_argument("--app")
    args = ap.parse_args()
    if not (args.api or args.app):
        ap.error("give --api and/or --app")
    if args.api:
        check_api(args.api.rstrip("/"))
    if args.app:
        check_app(args.app.rstrip("/"))
    sys.exit(1 if failures else 0)
