import pandas as pd
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, precision_score, recall_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification

torch.manual_seed(42)

df = pd.read_csv("stackoverflow_posts.csv")
top_tags = df["tag_name"].value_counts().head(20).index.tolist()
df = df[df["tag_name"].isin(top_tags)]
posts = df.groupby("post_id").agg({"title": "first", "tag_name": list}).reset_index()

y = np.zeros((len(posts), len(top_tags)), dtype=np.float32)
for i, tags in enumerate(posts["tag_name"]):
    for t in tags:
        y[i, top_tags.index(t)] = 1

x_train, x_test, y_train, y_test = train_test_split(
    posts["title"], y, test_size=0.2, random_state=42)

# tokenize
model_name = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

def tokenize(titles):
    return tokenizer(list(titles), padding="max_length", truncation=True,
                     max_length=40, return_tensors="pt")

train_enc = tokenize(x_train)
test_enc = tokenize(x_test)
y_train_t = torch.tensor(y_train)

# model
# multi label -> sigmoid + BCE loss
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)
model = AutoModelForSequenceClassification.from_pretrained(
    model_name, num_labels=len(top_tags), problem_type="multi_label_classification")
model.to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
loss_fn = torch.nn.BCEWithLogitsLoss()
epochs = 6
batch_size = 32

def predict(enc):
    model.eval()
    all_scores = []
    with torch.no_grad():
        for i in range(0, len(enc["input_ids"]), 64):
            ids = enc["input_ids"][i:i + 64].to(device)
            mask = enc["attention_mask"][i:i + 64].to(device)
            all_scores.append(model(input_ids=ids, attention_mask=mask).logits.cpu())
    return torch.cat(all_scores).numpy()

# training
for epoch in range(epochs):
    model.train()
    order = torch.randperm(len(y_train_t))
    total_loss = 0
    n_batches = 0
    for i in range(0, len(order), batch_size):
        idx = order[i:i + batch_size]
        ids = train_enc["input_ids"][idx].to(device)
        mask = train_enc["attention_mask"][idx].to(device)
        labels = y_train_t[idx].to(device)

        optimizer.zero_grad()
        logits = model(input_ids=ids, attention_mask=mask).logits
        loss = loss_fn(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    # test score after each epoch
    scores = predict(test_enc)
    pred = (scores > 0).astype(int)
    pred[np.arange(len(pred)), scores.argmax(axis=1)] = 1
    print("epoch", epoch + 1, "loss", round(total_loss / n_batches, 4),
          "F1 micro", round(f1_score(y_test, pred, average="micro"), 3), flush=True)

# final evaluation
print("F1 micro:", f1_score(y_test, pred, average="micro"))
print("F1 macro:", f1_score(y_test, pred, average="macro"))
print("precision:", precision_score(y_test, pred, average="micro"))
print("recall:", recall_score(y_test, pred, average="micro"))

# save
model.save_pretrained("model_dl_eduardo_migueis")
tokenizer.save_pretrained("model_dl_eduardo_migueis")
