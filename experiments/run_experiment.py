"""
Experiment Runner
-----------------
Runs multiple experiment configurations (prompt versions, model variants,
hyperparameter sweeps) and logs each to MLflow + W&B via evaluate_and_log().

Usage:
    python -m experiments.run_experiment
    python -m experiments.run_experiment --sweep
"""

import argparse
import logging
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.evaluate import EvalSample, EvalConfig, evaluate_and_log, EvalResult
from src.model_registry import promote_best_run

logger = logging.getLogger(__name__)
logging.basicConfig(level="INFO", format="%(asctime)s | %(levelname)s | %(message)s")


# ---------------------------------------------------------------------------
# Sample dataset — replace with your real RAG pipeline outputs
# ---------------------------------------------------------------------------

EVAL_SAMPLES = [
    EvalSample(
        question="What is MLflow used for?",
        answer="MLflow is an open-source platform for managing the end-to-end machine learning lifecycle, including experiment tracking, model versioning, and deployment.",
        contexts=[
            "MLflow is an open-source platform to manage the ML lifecycle.",
            "It includes experiment tracking, reproducible runs, model registry, and model serving.",
        ],
        ground_truth="MLflow is used for managing the ML lifecycle including tracking experiments, packaging code, and deploying models.",
    ),
    EvalSample(
        question="What metrics does RAGAS evaluate?",
        answer="RAGAS evaluates faithfulness, answer relevancy, context recall, and context precision for RAG pipelines.",
        contexts=[
            "RAGAS is a framework that helps evaluate RAG pipelines.",
            "Key metrics include faithfulness, answer relevancy, context recall, and context precision.",
        ],
        ground_truth="RAGAS evaluates faithfulness, answer relevancy, context recall, and context precision.",
    ),
    EvalSample(
        question="What is the difference between Staging and Production in MLflow?",
        answer="In MLflow's model registry, Staging is used for testing and validation before a model is promoted to Production, which serves live traffic.",
        contexts=[
            "MLflow Model Registry supports stage transitions: None, Staging, Production, and Archived.",
            "Models in Staging are tested before being promoted to Production.",
        ],
        ground_truth="Staging is for pre-production testing. Production serves live traffic. Models transition from Staging to Production after validation.",
    ),
    EvalSample(
        question="How does FastAPI integrate with MLflow?",
        answer="FastAPI can load a registered MLflow model using mlflow.pyfunc.load_model() and serve predictions via REST endpoints.",
        contexts=[
            "MLflow models can be loaded using mlflow.pyfunc.load_model with a model URI.",
            "FastAPI is a modern Python web framework for building REST APIs.",
        ],
        ground_truth="FastAPI serves MLflow models by loading them via mlflow.pyfunc.load_model and exposing prediction endpoints.",
    ),
    EvalSample(
        question="What is W&B used for in MLOps?",
        answer="Weights & Biases (W&B) is used for experiment tracking, hyperparameter optimization, model visualization, and team collaboration in ML projects.",
        contexts=[
            "Weights & Biases provides experiment tracking and visualization tools.",
            "W&B integrates with most ML frameworks and supports hyperparameter sweeps.",
        ],
        ground_truth="W&B is used for tracking experiments, visualizing metrics, and collaborating on ML projects.",
    ),
]


# ---------------------------------------------------------------------------
# Experiment configurations
# ---------------------------------------------------------------------------

EXPERIMENT_CONFIGS = [
    EvalConfig(
        model_name="gpt-4o-mini",
        prompt_version="v1-baseline",
        temperature=0.0,
        max_tokens=512,
        retriever_top_k=3,
        chunk_size=512,
        tags={"stage": "baseline", "team": "ml-platform"},
    ),
    EvalConfig(
        model_name="gpt-4o-mini",
        prompt_version="v2-chain-of-thought",
        temperature=0.0,
        max_tokens=768,
        retriever_top_k=5,
        chunk_size=512,
        tags={"stage": "experiment", "team": "ml-platform"},
    ),
    EvalConfig(
        model_name="gpt-4o",
        prompt_version="v1-baseline",
        temperature=0.0,
        max_tokens=512,
        retriever_top_k=3,
        chunk_size=256,
        tags={"stage": "experiment", "team": "ml-platform"},
    ),
]

HYPERPARAMETER_SWEEP = [
    EvalConfig(
        model_name="gpt-4o-mini",
        prompt_version="v2-chain-of-thought",
        temperature=temp,
        max_tokens=512,
        retriever_top_k=k,
        chunk_size=chunk,
        tags={"stage": "sweep", "team": "ml-platform"},
    )
    for temp in [0.0, 0.3]
    for k in [3, 5]
    for chunk in [256, 512]
]


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_experiments(configs: list[EvalConfig], auto_promote: bool = True) -> list[EvalResult]:
    results = []
    best: EvalResult | None = None

    for i, cfg in enumerate(configs, 1):
        logger.info(f"\n{'='*60}")
        logger.info(f"Run {i}/{len(configs)}: {cfg.model_name} | {cfg.prompt_version}")
        logger.info(f"{'='*60}")

        result = evaluate_and_log(EVAL_SAMPLES, cfg, log_wandb=True)
        results.append(result)

        # Track best by composite score (faithfulness + relevancy average)
        score = (result.faithfulness + result.answer_relevancy) / 2
        if best is None:
            best = result
        else:
            best_score = (best.faithfulness + best.answer_relevancy) / 2
            if score > best_score:
                best = result

    if auto_promote and best is not None:
        logger.info(f"\nBest run: {best.run_id} | faithfulness={best.faithfulness:.3f} | relevancy={best.answer_relevancy:.3f}")
        promoted = promote_best_run(best)
        if promoted:
            logger.info("Best model promoted to Production.")
        else:
            logger.warning("Best model did not meet promotion thresholds.")

    return results


def print_summary(results: list[EvalResult]) -> None:
    print("\n" + "="*70)
    print(f"{'Run ID':<36} {'Faith':>7} {'Relev':>7} {'Recall':>7} {'Precis':>7}")
    print("-"*70)
    for r in results:
        print(
            f"{r.run_id or 'N/A':<36} "
            f"{r.faithfulness:>7.3f} "
            f"{r.answer_relevancy:>7.3f} "
            f"{r.context_recall:>7.3f} "
            f"{r.context_precision:>7.3f}"
        )
    print("="*70)


def main():
    parser = argparse.ArgumentParser(description="Run LLM evaluation experiments")
    parser.add_argument("--sweep", action="store_true", help="Run full hyperparameter sweep")
    parser.add_argument("--no-promote", action="store_true", help="Skip auto-promotion to Production")
    args = parser.parse_args()

    configs = HYPERPARAMETER_SWEEP if args.sweep else EXPERIMENT_CONFIGS
    logger.info(f"Running {len(configs)} experiment(s). Sweep mode: {args.sweep}")

    results = run_experiments(configs, auto_promote=not args.no_promote)
    print_summary(results)


if __name__ == "__main__":
    main()
