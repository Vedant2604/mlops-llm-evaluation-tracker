"""
MLflow Model Registry Module
-----------------------------
Handles model registration, stage transitions (Staging → Production),
and fetching the best model version for serving.
"""

import logging
from typing import Optional

import mlflow
from mlflow.tracking import MlflowClient
from mlflow.entities.model_registry import ModelVersion

from src.config import config
from src.schemas import EvalResult

logger = logging.getLogger(__name__)


def _get_client() -> MlflowClient:
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    return MlflowClient()


def register_model(run_id: str, model_name: str = config.MODEL_NAME) -> ModelVersion:
    """
    Register a model from an MLflow run into the Model Registry.
    The run must have logged a model artifact under 'model/'.
    """
    model_uri = f"runs:/{run_id}/model"
    mv = mlflow.register_model(model_uri=model_uri, name=model_name)
    logger.info(f"Registered model '{model_name}' version {mv.version} from run {run_id}")
    return mv


def transition_to_staging(
    model_name: str,
    version: int,
    archive_existing: bool = True,
) -> None:
    """Transition a model version to Staging."""
    client = _get_client()
    client.transition_model_version_stage(
        name=model_name,
        version=str(version),
        stage=config.STAGE_STAGING,
        archive_existing_versions=archive_existing,
    )
    logger.info(f"Model '{model_name}' v{version} → Staging")


def transition_to_production(
    model_name: str,
    version: int,
    archive_existing: bool = True,
) -> None:
    """Transition a model version to Production (archives previous Production)."""
    client = _get_client()
    client.transition_model_version_stage(
        name=model_name,
        version=str(version),
        stage=config.STAGE_PRODUCTION,
        archive_existing_versions=archive_existing,
    )
    logger.info(f"Model '{model_name}' v{version} → Production")


def get_production_model_uri(model_name: str = config.MODEL_NAME) -> Optional[str]:
    """Return the model URI for the current Production version, or None."""
    client = _get_client()
    try:
        versions = client.search_model_versions(f"name='{model_name}'")
        prod_versions = [v for v in versions if v.current_stage == config.STAGE_PRODUCTION]
        if not prod_versions:
            logger.warning(f"No Production version found for '{model_name}'")
            return None
        uri = f"models:/{model_name}/Production"
        logger.info(f"Production model URI: {uri}")
        return uri
    except Exception as e:
        logger.warning(f"Could not query model registry: {e}")
        return None


def get_staging_model_uri(model_name: str = config.MODEL_NAME) -> Optional[str]:
    """Return the model URI for the current Staging version, or None."""
    client = _get_client()
    try:
        versions = client.search_model_versions(f"name='{model_name}'")
        staging_versions = [v for v in versions if v.current_stage == config.STAGE_STAGING]
    except Exception:
        return None
    if not staging_versions:
        return None
    return f"models:/{model_name}/Staging"


def promote_best_run(
    eval_result: EvalResult,
    model_name: str = config.MODEL_NAME,
    faithfulness_threshold: float = 0.7,
    relevancy_threshold: float = 0.7,
) -> bool:
    """
    Evaluate metrics against thresholds.
    If passing: register run → Staging → Production.
    Returns True if promoted, False otherwise.
    """
    if eval_result.run_id is None:
        logger.error("EvalResult has no run_id — cannot promote.")
        return False

    passes = (
        eval_result.faithfulness >= faithfulness_threshold
        and eval_result.answer_relevancy >= relevancy_threshold
    )

    if not passes:
        logger.info(
            f"Model did NOT meet promotion thresholds "
            f"(faithfulness={eval_result.faithfulness:.3f} >= {faithfulness_threshold}, "
            f"relevancy={eval_result.answer_relevancy:.3f} >= {relevancy_threshold})"
        )
        return False

    logger.info("Model meets thresholds — promoting to Production.")
    mv = register_model(eval_result.run_id, model_name)
    transition_to_staging(model_name, int(mv.version))
    transition_to_production(model_name, int(mv.version))
    return True


def list_model_versions(model_name: str = config.MODEL_NAME) -> list[dict]:
    """Return all registered versions with their stage and metrics."""
    client = _get_client()
    try:
        versions = client.search_model_versions(f"name='{model_name}'")
    except Exception:
        return []

    rows = []
    for v in versions:
        rows.append({
            "version":      v.version,
            "stage":        v.current_stage,
            "run_id":       v.run_id,
            "creation_time": v.creation_timestamp,
            "description":  v.description or "",
        })
    return sorted(rows, key=lambda r: int(r["version"]), reverse=True)
