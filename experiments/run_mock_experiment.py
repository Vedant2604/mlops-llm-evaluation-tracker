"""
Mock Experiment Runner
----------------------
Simulates realistic RAGAS evaluation scores and logs them to MLflow.
No API keys required — perfect for local dev and portfolio demos.

Usage:
    python -m experiments.run_mock_experiment
"""

import logging
import random
import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import mlflow
import pandas as pd

from src.config import config

logging.basicConfig(level="INFO", format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Experiment configurations to simulate
# ---------------------------------------------------------------------------

CONFIGS = [
    {
        "model_name":      "gpt-4o-mini",
        "prompt_version":  "v1-baseline",
        "temperature":     0.0,
        "max_tokens":      512,
        "retriever_top_k": 3,
        "chunk_size":      512,
        "tags":            {"stage": "baseline", "team": "ml-platform"},
        # Baseline: decent but not great
        "score_profile":   {"faithfulness": (0.68, 0.05), "answer_relevancy": (0.71, 0.04),
                            "context_recall": (0.65, 0.06), "context_precision": (0.70, 0.05)},
    },
    {
        "model_name":      "gpt-4o-mini",
        "prompt_version":  "v2-chain-of-thought",
        "temperature":     0.0,
        "max_tokens":      768,
        "retriever_top_k": 5,
        "chunk_size":      512,
        "tags":            {"stage": "experiment", "team": "ml-platform"},
        # CoT prompt: meaningfully better faithfulness
        "score_profile":   {"faithfulness": (0.82, 0.03), "answer_relevancy": (0.79, 0.04),
                            "context_recall": (0.76, 0.05), "context_precision": (0.78, 0.04)},
    },
    {
        "model_name":      "gpt-4o",
        "prompt_version":  "v2-chain-of-thought",
        "temperature":     0.0,
        "max_tokens":      512,
        "retriever_top_k": 5,
        "chunk_size":      256,
        "tags":            {"stage": "experiment", "team": "ml-platform"},
        # Bigger model + better prompt: best overall
        "score_profile":   {"faithfulness": (0.91, 0.02), "answer_relevancy": (0.88, 0.03),
                            "context_recall": (0.85, 0.03), "context_precision": (0.87, 0.03)},
    },
]

SAMPLE_QUESTIONS = [
    "What is MLflow used for?",
    "What metrics does RAGAS evaluate?",
    "What is the difference between Staging and Production in MLflow?",
    "How does FastAPI integrate with MLflow?",
    "What is W&B used for in MLOps?",
]


def simulate_metrics(profile: dict) -> dict[str, float]:
    """Generate realistic metric scores using a Gaussian profile."""
    metrics = {}
    for metric, (mean, std) in profile.items():
        value = random.gauss(mean, std)
        metrics[metric] = round(min(1.0, max(0.0, value)), 4)
    return metrics


def run_mock_experiments():
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT_NAME)

    results = []

    for i, cfg in enumerate(CONFIGS, 1):
        logger.info(f"\n{'='*60}")
        logger.info(f"Run {i}/{len(CONFIGS)}: {cfg['model_name']} | {cfg['prompt_version']}")
        logger.info(f"{'='*60}")

        # Simulate evaluation time
        time.sleep(1)
        metrics = simulate_metrics(cfg["score_profile"])

        logger.info(f"  faithfulness:      {metrics['faithfulness']:.4f}")
        logger.info(f"  answer_relevancy:  {metrics['answer_relevancy']:.4f}")
        logger.info(f"  context_recall:    {metrics['context_recall']:.4f}")
        logger.info(f"  context_precision: {metrics['context_precision']:.4f}")

        with mlflow.start_run(run_name=f"{cfg['model_name']}__{cfg['prompt_version']}") as run:
            # Log params
            mlflow.log_params({
                "model_name":      cfg["model_name"],
                "prompt_version":  cfg["prompt_version"],
                "temperature":     cfg["temperature"],
                "max_tokens":      cfg["max_tokens"],
                "retriever_top_k": cfg["retriever_top_k"],
                "chunk_size":      cfg["chunk_size"],
            })

            # Log metrics
            mlflow.log_metrics({**metrics, "num_samples": len(SAMPLE_QUESTIONS)})

            # Log tags
            mlflow.set_tags(cfg["tags"])

            # Log per-sample artifact
            artifact_df = pd.DataFrame([
                {"question": q, "simulated": True} for q in SAMPLE_QUESTIONS
            ])
            artifact_df.to_csv("eval_results.csv", index=False)
            mlflow.log_artifact("eval_results.csv")

            run_id = run.info.run_id
            logger.info(f"  MLflow run_id: {run_id}")

        results.append({**metrics, "run_id": run_id, "model": cfg["model_name"], "prompt": cfg["prompt_version"]})

    # Print summary table
    print("\n" + "="*80)
    print(f"{'Model':<14} {'Prompt':<26} {'Faith':>7} {'Relev':>7} {'Recall':>7} {'Precis':>7}")
    print("-"*80)
    for r in results:
        print(
            f"{r['model']:<14} {r['prompt']:<26} "
            f"{r['faithfulness']:>7.4f} {r['answer_relevancy']:>7.4f} "
            f"{r['context_recall']:>7.4f} {r['context_precision']:>7.4f}"
        )
    print("="*80)

    # Best run = highest avg of faithfulness + relevancy
    best = max(results, key=lambda r: (r["faithfulness"] + r["answer_relevancy"]) / 2)
    print(f"\nBest run: {best['model']} | {best['prompt']}")
    print(f"  faithfulness={best['faithfulness']:.4f}  relevancy={best['answer_relevancy']:.4f}")
    print(f"\nOpen MLflow at http://localhost:5000 to explore all runs.")

    return results


if __name__ == "__main__":
    run_mock_experiments()
