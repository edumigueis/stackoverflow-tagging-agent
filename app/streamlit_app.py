"""Streamlit front-end. Talks to the API (it never loads models itself).

    streamlit run app/streamlit_app.py

API location comes from the API_URL environment variable (default http://localhost:8000).
"""
import os

import pandas as pd
import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
if not API_URL.startswith("http"):  # Render's private network gives "host:port"
    API_URL = "http://" + API_URL
TIMEOUT = 90  # the free Render tier needs a while to wake up

EXAMPLES = [
    "How to center a div horizontally and vertically with CSS?",
    "Segmentation fault when freeing a pointer in C",
    "Convert a list of dictionaries to a pandas DataFrame in Python",
    "LINQ query to group by and sum in Entity Framework",
    "UITableView cell height changes when scrolling in Swift",
]

st.set_page_config(page_title="StackOverflow Tag Predictor", page_icon="🏷️", layout="wide")


@st.cache_data(ttl=60, show_spinner="Contacting API (it may be waking up)...")
def get_versions():
    r = requests.get(f"{API_URL}/versions", timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


def predict(title, version, top_k, threshold):
    r = requests.post(
        f"{API_URL}/predict", timeout=TIMEOUT,
        json={"title": title, "version": version, "top_k": top_k, "threshold": threshold},
    )
    r.raise_for_status()
    return r.json()["tags"]


def label(m):
    f1 = m["metrics"]["original_test"]["f1_micro"]
    return f"{m['version']} · {m['n_train_posts']:,} training posts · F1 {f1:.3f}"


def show_prediction(tags):
    chosen = [t["tag"] for t in tags if t["selected"]]
    st.markdown("**Predicted tags:** " + " ".join(f"`{t}`" for t in chosen))
    df = pd.DataFrame(tags).set_index("tag")[["score"]]
    st.bar_chart(df, horizontal=True)


st.title("🏷️ StackOverflow Tag Predictor")
st.caption("Type a question title and get the most likely tags (multi-label, 20 tags).")

try:
    info = get_versions()
except Exception as e:
    st.error(f"Cannot reach the API at {API_URL}. Start it with "
             f"`uvicorn tagger.api:app` or set API_URL.\n\n{e}")
    st.stop()

models = {m["version"]: m for m in info["versions"]}
with st.sidebar:
    st.header("Settings")
    version = st.selectbox(
        "Model version (training data size)", list(models),
        index=list(models).index(info["default"]), format_func=lambda v: label(models[v]),
        help="Newer versions are trained on more posts.",
    )
    st.caption(models[version]["description"])
    threshold = st.slider("Decision threshold", 0.1, 0.95, float(models[version]["threshold"]), 0.05,
                          help="Lower = more tags per question, higher = fewer but surer tags.")
    top_k = st.slider("Candidates to show", 3, 10, 6)
    compare = st.checkbox("Compare all versions side by side")
    st.divider()
    st.caption(f"API: {API_URL}")

if "title" not in st.session_state:
    st.session_state.title = EXAMPLES[0]
st.write("Examples:")
cols = st.columns(len(EXAMPLES))
for col, ex in zip(cols, EXAMPLES):
    if col.button(ex[:32] + "…", help=ex, width="stretch"):
        st.session_state.title = ex

title = st.text_input("Question title", key="title")

if title.strip() and len(title.strip()) >= 3:
    try:
        if compare:
            for col, v in zip(st.columns(len(models)), models):
                with col:
                    st.subheader(v)
                    st.caption(f"{models[v]['n_train_posts']:,} training posts")
                    show_prediction(predict(title, v, top_k, threshold))
        else:
            show_prediction(predict(title, version, top_k, threshold))
    except Exception as e:
        st.error(f"Prediction failed: {e}")

with st.expander("Model versions and metrics"):
    rows = []
    for m in models.values():
        for test_set, r in m["metrics"].items():
            rows.append({"version": m["version"], "training posts": m["n_train_posts"],
                         "test set": test_set, "test posts": r["n_test_posts"],
                         "F1 micro": r["f1_micro"], "F1 macro": r["f1_macro"],
                         "precision": r["precision_micro"], "recall": r["recall_micro"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("original_test = held-out 20% of the original data (same for every version). "
               "extra_test = held-out 20% of the posts fetched for v2.")
