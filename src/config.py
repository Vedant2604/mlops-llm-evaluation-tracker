import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    # OpenAI
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")

    # Weights & Biases
    WANDB_API_KEY: str = os.getenv("WANDB_API_KEY", "")
    WANDB_PROJECT: str = os.getenv("WANDB_PROJECT", "llm-mlops-pipeline")
    WANDB_ENTITY: str = os.getenv("WANDB_ENTITY", "")

    # MLflow
    MLFLOW_TRACKING_URI: str = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    MLFLOW_EXPERIMENT_NAME: str = os.getenv("MLFLOW_EXPERIMENT_NAME", "llm-eval-experiment")
    MODEL_NAME: str = "llm-rag-evaluator"

    # Stage names used in MLflow Model Registry
    STAGE_STAGING: str = "Staging"
    STAGE_PRODUCTION: str = "Production"
    STAGE_ARCHIVED: str = "Archived"

    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")


config = Config()
