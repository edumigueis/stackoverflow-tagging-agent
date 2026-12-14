"""Loading and splitting the post datasets.

CSV format (long): one row per (post, tag) with columns post_id, tag_name, title.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import SEED, TAGS, TEST_SIZE


def load_posts(path) -> pd.DataFrame:
    """Return one row per post: post_id, title, tags (only the supported TAGS)."""
    df = pd.read_csv(path)
    df = df[df["tag_name"].isin(TAGS)]
    return (
        df.groupby("post_id")
        .agg(title=("title", "first"), tags=("tag_name", list))
        .reset_index()
    )


def labels_matrix(posts: pd.DataFrame) -> np.ndarray:
    """Multi-hot matrix, shape (n_posts, len(TAGS))."""
    index = {t: i for i, t in enumerate(TAGS)}
    y = np.zeros((len(posts), len(TAGS)), dtype=np.int8)
    for row, tags in enumerate(posts["tags"]):
        for t in tags:
            y[row, index[t]] = 1
    return y


def split(posts: pd.DataFrame):
    """Deterministic 80/20 split. Returns (train_posts, test_posts)."""
    return train_test_split(posts, test_size=TEST_SIZE, random_state=SEED)
