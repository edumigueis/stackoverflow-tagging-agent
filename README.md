# StackOverflow Tag Predictor

Predicts the tags (multi-label, 20 tags) of a StackOverflow question from its title.

* **v1**: trained on the original dataset (2,617 training posts)
* **v2**: original dataset + 12,000 extra posts from 2010-2021 (14,617 training posts)

Both are served by one API; the Streamlit app has a dropdown to pick the version
(= amount of training data) and a "compare side by side" option.

| Model | Test set | F1 micro | F1 macro |
|---|---|---|---|
| v1 | original (655 posts, same for all versions) | 0.595 | 0.572 |
| v2 | original | 0.614 | 0.588 |
| v1 | extra / more recent (3,000 posts) | 0.479 | 0.466 |
| v2 | extra / more recent | 0.626 | 0.583 |

More data barely helps on the original (small, 2009-era) test set but helps a lot on
newer questions: v1 simply never saw modern vocabulary.

## Project layout

```
tagger/              the Python package
  config.py          paths + the fixed list of 20 tags
  data.py            load CSVs, build labels, train/test split
  model.py           TagModel: TF-IDF (words + chars) -> logistic regression
  fetch_data.py      builds data/v2_extra_posts.csv (more StackOverflow posts)
  train.py           trains + evaluates a version, saves it to models/<version>/
  api.py             FastAPI service (serves every version in models/)
app/streamlit_app.py Streamlit UI (calls the API)
data/                v1_stackoverflow_posts.csv, v2_extra_posts.csv
models/v1, models/v2 model.joblib + metadata.json (size, metrics, threshold)
scripts/smoke_check.py   checks a running API / Streamlit app (local or Render)
tests/               pytest (unit/, integration/, system/)
docs/TEST_PLAN.md    test strategy + manual UAT checklist
render.yaml          Render deployment (API + Streamlit)
legacy/              the original BERT / sentence-transformer experiments (not used)
```

## Run locally

```bash
pip install -r requirements-dev.txt

# 1. API  (docs at http://localhost:8000/docs)
uvicorn tagger.api:app --reload

# 2. Streamlit (second terminal)
streamlit run app/streamlit_app.py            # http://localhost:8501

# 3. Check both
python scripts/smoke_check.py --api http://localhost:8000 --app http://localhost:8501
```

## Tests

```bash
pytest                    # everything (unit + integration + system), ~15 s
pytest tests/unit         # white box: model, data, saved model files
pytest tests/integration  # API endpoints + Streamlit UI against the API
pytest -m system          # end-to-end: starts real uvicorn + streamlit
```

See [docs/TEST_PLAN.md](docs/TEST_PLAN.md) for the test levels, what is automated vs. manual, and the UAT checklist.

## Retrain / get more data

```bash
python -m tagger.fetch_data --per-shard 5000   # optional: fetch a bigger v2 dataset
python -m tagger.train all                     # or: v1 / v2
```

Data comes from the public Hugging Face mirror `mikex86/stackoverflow-posts` (the
StackExchange API throttled this IP, and the mirror needs no key). v2 always includes
the original data, never duplicates a v1 post, and all versions share the same test sets.
To add a version v3, add an entry to `VERSIONS` in `tagger/train.py`.

## Deploy on Render

1. Push this folder to a GitHub repo (models are committed, ~26 MB).
2. Render dashboard -> **New + -> Blueprint** -> select the repo. `render.yaml` creates
   `tagger-api` and `tagger-app`; the app gets the API address through `API_URL`.
3. Check the deployment:
   ```bash
   python scripts/smoke_check.py --api https://tagger-api.onrender.com --app https://tagger-app.onrender.com
   ```
   Free services sleep after inactivity, so the first request can take ~1 minute.

Versions in `requirements.txt` are pinned because the models are pickles: retrain if you
change the scikit-learn version.
