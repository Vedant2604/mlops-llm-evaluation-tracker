"""
Shared data schemas — imported by both evaluate.py and model_registry.py.
Keeping these separate avoids pulling heavy eval deps (ragas, wandb) into serve.py.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class EvalResult:
    """Aggregated evaluation results for one run."""
    faithfulness: float
    answer_relevancy: float
    context_recall: float
    context_precision: float
    num_samples: int
    run_id: Optional[str] = None
    model_version: Optional[int] = None

    def to_dict(self) -> dict:
        return {
            "faithfulness": self.faithfulness,
            "answer_relevancy": self.answer_relevancy,
            "context_recall": self.context_recall,
            "context_precision": self.context_precision,
            "num_samples": self.num_samples,
        }
