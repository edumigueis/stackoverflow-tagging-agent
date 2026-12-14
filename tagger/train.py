"""Train a model version and save it to models/<version>/.

    python -m tagger.train v1     # original dataset only
    python -m tagger.train v2     # original + extra posts (run fetch_data first)
    python -m tagger.train all

Every version is evaluated on the SAME two held-out test sets, so scores are comparable:
  * original_test: 20% of the original dataset (what v1 was always measured on)
  * extra_test:    20% of the extra posts (more recent / different distribution)
"""
import argparse
import json
import platform
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from .config import EXTRA_DATA, MODELS_DIR, SEED, TAGS, V1_DATA
from .data import labels_matrix, load_posts, split
from .model import TagModel

VERSIONS = {
    "v1": {"description": "Original dataset only", "use_extra": False},
    "v2": {"description": "Original dataset + posts fetched from the StackOverflow API",
           "use_extra": True},
}


def metrics(model, posts):
    y = labels_matrix(posts)
    pred = model.predict(posts["title"])
    return {
        "n_test_posts": len(posts),
        "f1_micro": round(f1_score(y, pred, average="micro", zero_division=0), 4),
        "f1_macro": round(f1_score(y, pred, average="macro", zero_division=0), 4),
        "precision_micro": round(precision_score(y, pred, average="micro", zero_division=0), 4),
        "recall_micro": round(recall_score(y, pred, average="micro", zero_division=0), 4),
    }


def pick_threshold(train_posts):
    """Choose the decision threshold on a validation split carved from the train set."""
    fit_part, val_part = train_test_split(train_posts, test_size=0.1, random_state=SEED)
    model = TagModel(TAGS).fit(fit_part["title"], labels_matrix(fit_part))
    y_val, proba = labels_matrix(val_part), model.predict_proba(val_part["title"])
    best = (0.0, 0.5)
    for thr in np.arange(0.3, 0.95, 0.05):
        pred = (proba >= thr).astype(int)
        pred[np.arange(len(pred)), proba.argmax(axis=1)] = 1
        best = max(best, (f1_score(y_val, pred, average="micro"), round(float(thr), 2)))
    return best[1]


def train_version(version: str):
    spec = VERSIONS[version]
    orig_train, orig_test = split(load_posts(V1_DATA))
    train = orig_train
    sources = {"original": len(orig_train)}
    extra_train, extra_test = None, None
    if EXTRA_DATA.exists():
        extra_train, extra_test = split(load_posts(EXTRA_DATA))
    if spec["use_extra"]:
        if extra_train is None:
            raise SystemExit(f"{EXTRA_DATA} not found. Run: python -m tagger.fetch_data")
        train = pd.concat([orig_train, extra_train], ignore_index=True)
        sources["extra"] = len(extra_train)

    print(f"[{version}] training on {len(train)} posts {sources}")
    threshold = pick_threshold(train)
    model = TagModel(TAGS, threshold=threshold).fit(train["title"], labels_matrix(train))

    results = {"original_test": metrics(model, orig_test)}
    if extra_test is not None:
        results["extra_test"] = metrics(model, extra_test)
    for name, m in results.items():
        print(f"[{version}] {name}: {m}")

    out = MODELS_DIR / version
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "model.joblib", compress=3)
    meta = {
        "version": version,
        "description": spec["description"],
        "n_train_posts": len(train),
        "train_sources": sources,
        "threshold": threshold,
        "labels": TAGS,
        "metrics": results,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn": sklearn.__version__,
        "python": platform.python_version(),
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[{version}] saved to {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("version", choices=[*VERSIONS, "all"])
    args = ap.parse_args()
    for v in (VERSIONS if args.version == "all" else [args.version]):
        train_version(v)


if __name__ == "__main__":
    main()
