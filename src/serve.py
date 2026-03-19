"""
FastAPI Model Serving Endpoint
-------------------------------
Loads the Production model from MLflow Model Registry and serves
predictions via REST API.

Start with:
    uvicorn src.serve:app --host 0.0.0.0 --port 8000 --reload
"""

import logging
from contextlib import asynccontextmanager
from typing import Optional

import mlflow.pyfunc
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import config
from src.model_registry import get_production_model_uri, list_model_versions

logger = logging.getLogger(__name__)
logging.basicConfig(level=config.LOG_LEVEL)

# Global model handle (loaded at startup)
_model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load Production model on startup, release on shutdown."""
    global _model
    uri = get_production_model_uri()
    if uri:
        logger.info(f"Loading Production model from: {uri}")
        _model = mlflow.pyfunc.load_model(uri)
        logger.info("Model loaded successfully.")
    else:
        logger.warning("No Production model found — /predict will return 503.")
    yield
    _model = None
    logger.info("Model unloaded.")


app = FastAPI(
    title="LLM MLOps — Model Serving API",
    description="Serves the best registered Production model from MLflow Model Registry.",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class PredictRequest(BaseModel):
    question: str = Field(..., description="User question to send to the model")
    contexts: list[str] = Field(
        default_factory=list,
        description="Retrieved context passages for the RAG pipeline",
    )
    prompt_template: Optional[str] = Field(
        default=None,
        description="Optional override prompt template",
    )


class PredictResponse(BaseModel):
    answer: str
    model_name: str
    model_stage: str = "Production"
    run_id: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    mlflow_tracking_uri: str


class ModelVersionInfo(BaseModel):
    version: str
    stage: str
    run_id: str
    description: str


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse, tags=["Infrastructure"])
async def health():
    """Health check — confirms the service is up and whether a model is loaded."""
    return HealthResponse(
        status="ok",
        model_loaded=_model is not None,
        mlflow_tracking_uri=config.MLFLOW_TRACKING_URI,
    )


@app.post("/predict", response_model=PredictResponse, tags=["Inference"])
async def predict(request: PredictRequest):
    """
    Run inference using the Production model.
    The model receives a dict with 'question' and 'contexts'.
    """
    if _model is None:
        raise HTTPException(
            status_code=503,
            detail="No Production model is loaded. Run an experiment and promote a model first.",
        )

    import pandas as pd
    input_df = pd.DataFrame([{
        "question": request.question,
        "contexts": " ".join(request.contexts),
        "prompt_template": request.prompt_template or "",
    }])

    try:
        raw = _model.predict(input_df)
        # raw may be a DataFrame, list, or array depending on the logged model
        if hasattr(raw, "iloc"):
            answer = str(raw.iloc[0])
        elif isinstance(raw, (list, tuple)):
            answer = str(raw[0])
        else:
            answer = str(raw)
    except Exception as e:
        logger.error(f"Prediction error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

    return PredictResponse(
        answer=answer,
        model_name=config.MODEL_NAME,
    )


@app.get("/models", response_model=list[ModelVersionInfo], tags=["Registry"])
async def list_models():
    """List all registered model versions and their stages."""
    versions = list_model_versions(config.MODEL_NAME)
    return [
        ModelVersionInfo(
            version=str(v["version"]),
            stage=v["stage"],
            run_id=v["run_id"] or "",
            description=v["description"],
        )
        for v in versions
    ]


@app.get("/models/production-uri", tags=["Registry"])
async def production_uri():
    """Return the URI of the current Production model."""
    uri = get_production_model_uri(config.MODEL_NAME)
    if not uri:
        raise HTTPException(status_code=404, detail="No Production model registered.")
    return {"uri": uri}
