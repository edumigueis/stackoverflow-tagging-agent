"""FastAPI service. Serves every model version found in models/.

    uvicorn tagger.api:app --reload          # then open http://localhost:8000/docs
"""
import json
from contextlib import asynccontextmanager

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import MODELS_DIR

MODELS: dict = {}    # version -> TagModel
METADATA: dict = {}  # version -> metadata.json content


def load_models():
    MODELS.clear()
    METADATA.clear()
    for folder in sorted(MODELS_DIR.glob("v*")):
        if (folder / "model.joblib").exists():
            MODELS[folder.name] = joblib.load(folder / "model.joblib")
            METADATA[folder.name] = json.loads((folder / "metadata.json").read_text("utf-8"))


def latest_version() -> str:
    return max(MODELS, key=lambda v: int(v[1:]))


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_models()
    yield


app = FastAPI(title="StackOverflow Tag Predictor", version="2.0", lifespan=lifespan)


class PredictRequest(BaseModel):
    title: str = Field(min_length=3, max_length=300, examples=["How to center a div in CSS?"])
    version: str | None = Field(None, description="Model version, defaults to the latest")
    top_k: int = Field(5, ge=1, le=20)
    threshold: float | None = Field(None, ge=0, le=1, description="Override the model threshold")


class TagScore(BaseModel):
    tag: str
    score: float
    selected: bool


class PredictResponse(BaseModel):
    version: str
    tags: list[TagScore]


@app.get("/health")
def health():
    return {"status": "ok", "versions": sorted(MODELS), "default_version": latest_version()}


@app.get("/versions")
def versions():
    """Metadata (data size, metrics, ...) of every available model version."""
    return {"default": latest_version(), "versions": [METADATA[v] for v in sorted(MODELS)]}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    version = req.version or latest_version()
    if version not in MODELS:
        raise HTTPException(404, f"Unknown version '{version}'. Available: {sorted(MODELS)}")
    tags = MODELS[version].predict_tags(req.title, req.threshold, req.top_k)
    return {"version": version, "tags": tags}
