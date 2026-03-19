"""
Tests for the evaluation module.
Runs without real API keys by mocking RAGAS and MLflow calls.
These tests execute in GitHub Actions CI on every commit.
"""

import pytest
from unittest.mock import patch, MagicMock
import pandas as pd

from src.evaluate import (
    EvalSample,
    EvalConfig,
    EvalResult,
    _build_ragas_dataset,
    run_ragas_eval,
    log_to_mlflow,
    evaluate_and_log,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_data():
    return [
        EvalSample(
            question="What is MLflow?",
            answer="MLflow is an ML lifecycle management platform.",
            contexts=["MLflow is an open-source platform for ML lifecycle management."],
            ground_truth="MLflow manages the ML lifecycle including experiment tracking.",
        ),
        EvalSample(
            question="What does RAGAS evaluate?",
            answer="RAGAS evaluates RAG pipelines using faithfulness and relevancy.",
            contexts=["RAGAS is a framework for evaluating Retrieval Augmented Generation pipelines."],
            ground_truth="RAGAS evaluates faithfulness, relevancy, context recall, and precision.",
        ),
    ]


@pytest.fixture
def eval_config():
    return EvalConfig(
        model_name="gpt-4o-mini",
        prompt_version="v1-test",
        temperature=0.0,
        max_tokens=256,
        retriever_top_k=3,
        chunk_size=512,
        tags={"env": "test"},
    )


MOCK_METRICS = {
    "faithfulness": 0.85,
    "answer_relevancy": 0.90,
    "context_recall": 0.80,
    "context_precision": 0.75,
}


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------

class TestBuildDataset:
    def test_returns_correct_columns(self, sample_data):
        ds = _build_ragas_dataset(sample_data)
        assert set(ds.column_names) == {"question", "answer", "contexts", "ground_truth"}

    def test_correct_row_count(self, sample_data):
        ds = _build_ragas_dataset(sample_data)
        assert len(ds) == len(sample_data)

    def test_contexts_are_lists(self, sample_data):
        ds = _build_ragas_dataset(sample_data)
        for ctx in ds["contexts"]:
            assert isinstance(ctx, list)


class TestEvalConfig:
    def test_default_values(self):
        cfg = EvalConfig()
        assert cfg.model_name == "gpt-4o-mini"
        assert cfg.temperature == 0.0
        assert cfg.tags == {}

    def test_custom_values(self, eval_config):
        assert eval_config.prompt_version == "v1-test"
        assert eval_config.retriever_top_k == 3


class TestEvalResult:
    def test_to_dict_keys(self):
        result = EvalResult(
            faithfulness=0.8,
            answer_relevancy=0.9,
            context_recall=0.75,
            context_precision=0.7,
            num_samples=5,
        )
        d = result.to_dict()
        assert set(d.keys()) == {
            "faithfulness", "answer_relevancy", "context_recall",
            "context_precision", "num_samples"
        }

    def test_to_dict_values(self):
        result = EvalResult(
            faithfulness=0.8, answer_relevancy=0.9,
            context_recall=0.75, context_precision=0.7, num_samples=5,
        )
        assert result.to_dict()["faithfulness"] == 0.8
        assert result.to_dict()["num_samples"] == 5


class TestRunRagasEval:
    @patch("src.evaluate.evaluate")
    def test_returns_all_metric_keys(self, mock_evaluate, sample_data):
        mock_evaluate.return_value = MOCK_METRICS
        metrics = run_ragas_eval(sample_data)
        assert set(metrics.keys()) == {
            "faithfulness", "answer_relevancy", "context_recall", "context_precision"
        }

    @patch("src.evaluate.evaluate")
    def test_metric_values_are_floats(self, mock_evaluate, sample_data):
        mock_evaluate.return_value = MOCK_METRICS
        metrics = run_ragas_eval(sample_data)
        for v in metrics.values():
            assert isinstance(v, float)

    @patch("src.evaluate.evaluate")
    def test_correct_metric_values(self, mock_evaluate, sample_data):
        mock_evaluate.return_value = MOCK_METRICS
        metrics = run_ragas_eval(sample_data)
        assert metrics["faithfulness"] == pytest.approx(0.85)
        assert metrics["answer_relevancy"] == pytest.approx(0.90)


class TestLogToMlflow:
    @patch("src.evaluate.mlflow")
    def test_returns_run_id(self, mock_mlflow, eval_config):
        mock_run = MagicMock()
        mock_run.info.run_id = "test-run-123"
        mock_mlflow.start_run.return_value.__enter__ = MagicMock(return_value=mock_run)
        mock_mlflow.start_run.return_value.__exit__ = MagicMock(return_value=False)

        run_id = log_to_mlflow(eval_config, MOCK_METRICS, num_samples=2)
        assert run_id == "test-run-123"

    @patch("src.evaluate.mlflow")
    def test_logs_params_and_metrics(self, mock_mlflow, eval_config):
        mock_run = MagicMock()
        mock_run.info.run_id = "abc"
        mock_mlflow.start_run.return_value.__enter__ = MagicMock(return_value=mock_run)
        mock_mlflow.start_run.return_value.__exit__ = MagicMock(return_value=False)

        log_to_mlflow(eval_config, MOCK_METRICS, num_samples=2)

        mock_mlflow.log_params.assert_called_once()
        mock_mlflow.log_metrics.assert_called_once()
        mock_mlflow.set_tags.assert_called_once()


class TestEvaluateAndLog:
    @patch("src.evaluate.log_to_wandb")
    @patch("src.evaluate.log_to_mlflow")
    @patch("src.evaluate.run_ragas_eval")
    def test_returns_eval_result(self, mock_ragas, mock_mlflow, mock_wandb, sample_data, eval_config):
        mock_ragas.return_value = MOCK_METRICS
        mock_mlflow.return_value = "run-xyz"

        result = evaluate_and_log(sample_data, eval_config, log_wandb=True)

        assert isinstance(result, EvalResult)
        assert result.run_id == "run-xyz"
        assert result.faithfulness == pytest.approx(0.85)
        assert result.num_samples == len(sample_data)

    @patch("src.evaluate.log_to_wandb")
    @patch("src.evaluate.log_to_mlflow")
    @patch("src.evaluate.run_ragas_eval")
    def test_wandb_called_when_enabled(self, mock_ragas, mock_mlflow, mock_wandb, sample_data, eval_config):
        mock_ragas.return_value = MOCK_METRICS
        mock_mlflow.return_value = "run-xyz"

        evaluate_and_log(sample_data, eval_config, log_wandb=True)
        mock_wandb.assert_called_once()

    @patch("src.evaluate.log_to_wandb")
    @patch("src.evaluate.log_to_mlflow")
    @patch("src.evaluate.run_ragas_eval")
    def test_wandb_skipped_when_disabled(self, mock_ragas, mock_mlflow, mock_wandb, sample_data, eval_config):
        mock_ragas.return_value = MOCK_METRICS
        mock_mlflow.return_value = "run-xyz"

        evaluate_and_log(sample_data, eval_config, log_wandb=False)
        mock_wandb.assert_not_called()
