"""The tag model: TF-IDF (words + characters) -> one-vs-rest logistic regression."""
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier


class TagModel:
    def __init__(self, labels, threshold: float = 0.5, C: float = 10.0):
        self.labels = list(labels)
        self.threshold = threshold
        self.C = C
        self.word_vec = TfidfVectorizer(
            ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"[\w#+.\-]+"
        )
        self.char_vec = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True
        )
        # "balanced" because some tags are much rarer than others
        self.clf = OneVsRestClassifier(
            LogisticRegression(C=C, max_iter=2000, class_weight="balanced"), n_jobs=-1
        )

    def _features(self, titles, fit=False):
        titles = list(titles)
        if fit:
            w, c = self.word_vec.fit_transform(titles), self.char_vec.fit_transform(titles)
        else:
            w, c = self.word_vec.transform(titles), self.char_vec.transform(titles)
        return hstack([w, c]).tocsr()

    def fit(self, titles, y):
        self.clf.fit(self._features(titles, fit=True), y)
        return self

    def predict_proba(self, titles) -> np.ndarray:
        return self.clf.predict_proba(self._features(titles))

    def predict(self, titles, threshold: float | None = None) -> np.ndarray:
        """Multi-hot predictions. Every title gets at least its top-1 tag."""
        thr = self.threshold if threshold is None else threshold
        proba = self.predict_proba(titles)
        pred = (proba >= thr).astype(int)
        pred[np.arange(len(pred)), proba.argmax(axis=1)] = 1
        return pred

    def predict_tags(self, title: str, threshold: float | None = None, top_k: int = 5):
        """Tags for one title as [{"tag", "score", "selected"}], best first."""
        thr = self.threshold if threshold is None else threshold
        proba = self.predict_proba([title])[0]
        order = np.argsort(-proba)[:top_k]
        return [
            {"tag": self.labels[i], "score": float(proba[i]),
             "selected": bool(proba[i] >= thr or i == order[0])}
            for i in order
        ]
