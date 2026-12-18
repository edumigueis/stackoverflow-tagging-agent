from tagger.config import TAGS, V1_DATA
from tagger.data import labels_matrix, load_posts, split


def test_posts_and_labels():
    posts = load_posts(V1_DATA)
    y = labels_matrix(posts)
    assert y.shape == (len(posts), len(TAGS))
    assert y.sum(axis=1).min() >= 1  # every post has at least one supported tag


def test_split_is_deterministic():
    a, _ = split(load_posts(V1_DATA))
    b, _ = split(load_posts(V1_DATA))
    assert a["post_id"].tolist() == b["post_id"].tolist()


def test_labels_matrix_multi_hot():
    import pandas as pd
    posts = pd.DataFrame({"post_id": [1, 2], "title": ["a", "b"], "tags": [["php", "mysql"], ["css"]]})
    y = labels_matrix(posts)
    assert y.tolist()[0][TAGS.index("php")] == 1 and y[0].sum() == 2
    assert y[1].sum() == 1
