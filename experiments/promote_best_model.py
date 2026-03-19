"""
Promote Best Model to Production
---------------------------------
Logs a mock pyfunc model artifact to the best experiment run,
registers it in the MLflow Model Registry, and promotes it
None → Staging → Production.

Usage:
    python -m experiments.promote_best_model
"""

import sys
import os
import logging
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import mlflow
import mlflow.pyfunc
import pandas as pd

from src.config import config

logging.basicConfig(level="INFO", format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Mock pyfunc model — simulates a RAG answer generator
# ---------------------------------------------------------------------------

class MockRAGModel(mlflow.pyfunc.PythonModel):
    """
    A stand-in for a real LLM-based RAG model.
    In production this would call OpenAI / your LLM of choice.
    """

    def __init__(self, model_name: str, prompt_version: str):
        self.model_name = model_name
        self.prompt_version = prompt_version

    def predict(self, context, model_input: pd.DataFrame) -> list[str]:
        answers = []
        for _, row in model_input.iterrows():
            question = row.get("question", "")
            contexts = row.get("contexts", "")
            answer = (
                f"[{self.model_name} | {self.prompt_version}] "
                f"Based on the provided context: {contexts[:100]}... "
                f"The answer to '{question}' is retrieved from the knowledge base."
            )
            answers.append(answer)
        return answers


# ---------------------------------------------------------------------------
# Main promotion flow
# ---------------------------------------------------------------------------

def promote_best_model():
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT_NAME)

    # Best config from our mock experiment run
    best_config = {
        "model_name":      "gpt-4o",
        "prompt_version":  "v2-chain-of-thought",
        "temperature":     0.0,
        "max_tokens":      512,
        "retriever_top_k": 5,
        "chunk_size":      256,
    }
    best_metrics = {
        "faithfulness":      0.9265,
        "answer_relevancy":  0.9624,
        "context_recall":    0.8648,
        "context_precision": 0.8143,
        "num_samples":       5,
    }

    logger.info("Logging best model run to MLflow...")

    with mlflow.start_run(run_name="best-model__gpt-4o__v2-chain-of-thought") as run:
        # Log params and metrics
        mlflow.log_params(best_config)
        mlflow.log_metrics(best_metrics)
        mlflow.set_tags({
            "stage": "production-candidate",
            "team":  "ml-platform",
            "promoted_by": "promote_best_model.py",
        })

        # Log the mock pyfunc model as an artifact
        model = MockRAGModel(
            model_name=best_config["model_name"],
            prompt_version=best_config["prompt_version"],
        )
        mlflow.pyfunc.log_model(
            artifact_path="model",
            python_model=model,
        )

        run_id = run.info.run_id
        logger.info(f"Run logged: {run_id}")

    # Register model in the Model Registry
    logger.info(f"Registering model '{config.MODEL_NAME}' from run {run_id}...")
    model_uri = f"runs:/{run_id}/model"
    mv = mlflow.register_model(model_uri=model_uri, name=config.MODEL_NAME)
    version = int(mv.version)
    logger.info(f"Registered as version {version}")

    # Wait for registration to complete
    time.sleep(2)

    from mlflow.tracking import MlflowClient
    client = MlflowClient()

    # Transition to Staging
    logger.info(f"Transitioning v{version} → Staging...")
    client.transition_model_version_stage(
        name=config.MODEL_NAME,
        version=str(version),
        stage="Staging",
        archive_existing_versions=True,
    )
    time.sleep(1)

    # Transition to Production
    logger.info(f"Transitioning v{version} → Production...")
    client.transition_model_version_stage(
        name=config.MODEL_NAME,
        version=str(version),
        stage="Production",
        archive_existing_versions=True,
    )

    logger.info(f"\n{'='*55}")
    logger.info(f"  Model '{config.MODEL_NAME}' v{version} is now in PRODUCTION")
    logger.info(f"  faithfulness:     {best_metrics['faithfulness']}")
    logger.info(f"  answer_relevancy: {best_metrics['answer_relevancy']}")
    logger.info(f"  MLflow URI:       models:/{config.MODEL_NAME}/Production")
    logger.info(f"{'='*55}")
    logger.info("Restart the FastAPI server to load the Production model.")


if __name__ == "__main__":
    promote_best_model()
