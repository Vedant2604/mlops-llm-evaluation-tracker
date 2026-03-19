"""
RAGAS Evaluation Module
-----------------------
Runs faithfulness, answer relevancy, and context recall evaluation
on LLM responses and logs all metrics to MLflow + W&B.
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import mlflow
import wandb
import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_recall,
    context_precision,
)

from src.config import config
from src.schemas import EvalResult

logging.basicConfig(level=config.LOG_LEVEL)
logger = logging.getLogger(__name__)


@dataclass
class EvalSample:
    """A single RAG evaluation sample."""
    question: str
    answer: str
    contexts: list[str]
    ground_truth: str


@dataclass
class EvalConfig:
    """Hyperparameters and metadata for one experiment run."""
    model_name: str = "gpt-4o-mini"
    prompt_version: str = "v1"
    temperature: float = 0.0
    max_tokens: int = 512
    retriever_top_k: int = 3
    chunk_size: int = 512
    tags: dict = field(default_factory=dict)



def _build_ragas_dataset(samples: list[EvalSample]) -> Dataset:
    """Convert EvalSample list to RAGAS-compatible HuggingFace Dataset."""
    return Dataset.from_dict({
        "question":     [s.question for s in samples],
        "answer":       [s.answer for s in samples],
        "contexts":     [s.contexts for s in samples],
        "ground_truth": [s.ground_truth for s in samples],
    })


def run_ragas_eval(samples: list[EvalSample]) -> dict[str, float]:
    """Run RAGAS metrics on a list of samples. Returns metric name → score."""
    dataset = _build_ragas_dataset(samples)
    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_recall, context_precision],
    )
    return {
        "faithfulness":       float(result["faithfulness"]),
        "answer_relevancy":   float(result["answer_relevancy"]),
        "context_recall":     float(result["context_recall"]),
        "context_precision":  float(result["context_precision"]),
    }


def log_to_mlflow(
    eval_cfg: EvalConfig,
    metrics: dict[str, float],
    num_samples: int,
    artifact_df: Optional[pd.DataFrame] = None,
) -> str:
    """
    Log params, metrics, and optional per-sample artifact to MLflow.
    Returns the MLflow run_id.
    """
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT_NAME)

    with mlflow.start_run() as run:
        # --- params ---
        mlflow.log_params({
            "model_name":     eval_cfg.model_name,
            "prompt_version": eval_cfg.prompt_version,
            "temperature":    eval_cfg.temperature,
            "max_tokens":     eval_cfg.max_tokens,
            "retriever_top_k": eval_cfg.retriever_top_k,
            "chunk_size":     eval_cfg.chunk_size,
        })

        # --- metrics ---
        mlflow.log_metrics({**metrics, "num_samples": num_samples})

        # --- tags ---
        mlflow.set_tags(eval_cfg.tags)

        # --- artifact: per-sample results CSV ---
        if artifact_df is not None:
            artifact_path = "eval_results.csv"
            artifact_df.to_csv(artifact_path, index=False)
            mlflow.log_artifact(artifact_path)
            logger.info("Logged per-sample artifact to MLflow.")

        run_id = run.info.run_id
        logger.info(f"MLflow run logged: {run_id}")
        return run_id


def log_to_wandb(
    eval_cfg: EvalConfig,
    metrics: dict[str, float],
    num_samples: int,
    run_id: str,
) -> None:
    """Log the same experiment data to Weights & Biases."""
    if not config.WANDB_API_KEY:
        logger.warning("WANDB_API_KEY not set — skipping W&B logging.")
        return

    wandb.init(
        project=config.WANDB_PROJECT,
        entity=config.WANDB_ENTITY or None,
        name=f"{eval_cfg.model_name}_{eval_cfg.prompt_version}",
        config={
            "model_name":      eval_cfg.model_name,
            "prompt_version":  eval_cfg.prompt_version,
            "temperature":     eval_cfg.temperature,
            "max_tokens":      eval_cfg.max_tokens,
            "retriever_top_k": eval_cfg.retriever_top_k,
            "chunk_size":      eval_cfg.chunk_size,
            "mlflow_run_id":   run_id,
            "num_samples":     num_samples,
        },
        tags=list(eval_cfg.tags.values()),
        reinit=True,
    )
    wandb.log(metrics)
    wandb.finish()
    logger.info("W&B run logged.")


def evaluate_and_log(
    samples: list[EvalSample],
    eval_cfg: EvalConfig,
    log_wandb: bool = True,
) -> EvalResult:
    """
    End-to-end: run RAGAS eval → log to MLflow → optionally log to W&B.
    Returns an EvalResult with all scores and the MLflow run_id.
    """
    logger.info(f"Starting eval: model={eval_cfg.model_name}, prompt={eval_cfg.prompt_version}, n={len(samples)}")

    metrics = run_ragas_eval(samples)

    # Build per-sample DataFrame for artifact logging
    artifact_df = pd.DataFrame([
        {
            "question":    s.question,
            "answer":      s.answer,
            "ground_truth": s.ground_truth,
            "num_contexts": len(s.contexts),
        }
        for s in samples
    ])

    run_id = log_to_mlflow(eval_cfg, metrics, len(samples), artifact_df)

    if log_wandb:
        log_to_wandb(eval_cfg, metrics, len(samples), run_id)

    logger.info(f"Eval complete. Metrics: {metrics}")

    return EvalResult(
        faithfulness=metrics["faithfulness"],
        answer_relevancy=metrics["answer_relevancy"],
        context_recall=metrics["context_recall"],
        context_precision=metrics["context_precision"],
        num_samples=len(samples),
        run_id=run_id,
    )
