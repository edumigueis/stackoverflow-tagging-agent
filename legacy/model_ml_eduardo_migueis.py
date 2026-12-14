import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from scipy.sparse import hstack, csr_matrix
from sentence_transformers import SentenceTransformer
from sklearn.metrics import f1_score, precision_score, recall_score

# load the data
df = pd.read_csv("stackoverflow_posts.csv")
print(df.shape)

top_tags = df["tag_name"].value_counts().head(20).index.tolist()
df = df[df["tag_name"].isin(top_tags)]

# one row per post with its list of tags
posts = df.groupby("post_id").agg({"title": "first", "tag_name": list}).reset_index()
print("number of posts:", len(posts))

y = np.zeros((len(posts), len(top_tags)))
for i, tags in enumerate(posts["tag_name"]):
    for t in tags:
        y[i, top_tags.index(t)] = 1

# train / test split
x_train, x_test, y_train, y_test = train_test_split(
    posts["title"], y, test_size=0.2, random_state=42)

word_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"[\w#+.\-]+")

char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)

embedder = SentenceTransformer("all-MiniLM-L6-v2")

def get_features(titles, fit=False):
    if fit:
        w = word_vec.fit_transform(titles)
        c = char_vec.fit_transform(titles)
    else:
        w = word_vec.transform(titles)
        c = char_vec.transform(titles)
    e = embedder.encode(list(titles), batch_size=64, normalize_embeddings=True)
    return hstack([w, c, csr_matrix(e)]).tocsr()

x_train_vec = get_features(x_train, fit=True)
x_test_vec = get_features(x_test)

# train
# balanced because some tags are rare
# C=10 and threshold 0.5 chosen on a validation split of the train set
model = OneVsRestClassifier(LogisticRegression(C=10, max_iter=2000, class_weight="balanced"))
model.fit(x_train_vec, y_train)

threshold = 0.5
scores = model.decision_function(x_test_vec)
pred = (scores > threshold).astype(int)
pred[np.arange(len(pred)), scores.argmax(axis=1)] = 1

print("F1 micro:", f1_score(y_test, pred, average="micro"))
print("F1 macro:", f1_score(y_test, pred, average="macro"))
print("precision:", precision_score(y_test, pred, average="micro"))
print("recall:", recall_score(y_test, pred, average="micro"))

joblib.dump((word_vec, char_vec, model, top_tags), "model_ml_eduardo_migueis.joblib")
