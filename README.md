# MLOps Pipeline for LLM Evaluation & Experiment Tracking

A production-grade MLOps pipeline demonstrating end-to-end LLM experiment tracking, automated evaluation, model versioning, and serving — built with **MLflow**, **W&B**, **RAGAS**, **FastAPI**, **Docker**, and **GitHub Actions**.

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    GitHub Actions CI                     │
│  push → run tests → eval suite → log to MLflow + W&B   │
└────────────────────────┬────────────────────────────────┘
                         │
          ┌──────────────▼──────────────┐
          │     Experiment Runner        │
          │  (prompt/model/hyperparam)   │
          └──────────────┬──────────────┘
                         │ RAGAS metrics
          ┌──────────────▼──────────────┐
          │   MLflow Tracking Server     │◄──── W&B (mirrored)
          │   Experiment + Artifact log  │
          └──────────────┬──────────────┘
                         │ best run passes threshold
          ┌──────────────▼──────────────┐
          │   MLflow Model Registry      │
          │   None → Staging → Prod      │
          └──────────────┬──────────────┘
                         │ load Production model
          ┌──────────────▼──────────────┐
          │     FastAPI Serving          │
          │  /predict  /health  /models  │
          └─────────────────────────────┘
```

## Tracked Metrics (RAGAS)

| Metric | What it measures |
|---|---|
| **Faithfulness** | Is the answer grounded in the retrieved context? |
| **Answer Relevancy** | Does the answer address the question? |
| **Context Recall** | How much of the ground truth is covered by context? |
| **Context Precision** | Is the retrieved context relevant (no noise)? |

## Quick Start

### 1. Clone and install
```bash
git clone https://github.com/yourusername/llm-mlops-pipeline
cd llm-mlops-pipeline
python -m venv venv && source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment
```bash
cp .env.example .env
# Fill in OPENAI_API_KEY, WANDB_API_KEY, etc.
```

### 3. Start MLflow tracking server
```bash
mlflow ui --host 0.0.0.0 --port 5000
# Open http://localhost:5000
```

### 4. Run experiments
```bash
# Run 3 preset configurations (model variants + prompt versions)
python -m experiments.run_experiment

# Run full hyperparameter sweep (8 configs)
python -m experiments.run_experiment --sweep

# Run without auto-promoting to Production
python -m experiments.run_experiment --no-promote
```

### 5. Start the API server
```bash
uvicorn src.serve:app --host 0.0.0.0 --port 8000 --reload
# Open http://localhost:8000/docs
```

### 6. Call the prediction endpoint
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is MLflow?",
    "contexts": ["MLflow is an open-source ML lifecycle management platform."]
  }'
```

## Docker (full stack)
```bash
docker compose up --build
# MLflow UI → http://localhost:5000
# FastAPI   → http://localhost:8000/docs
```

## Run Tests
```bash
pytest tests/ -v
```

## Model Promotion Logic

After each experiment run, the pipeline checks:
- `faithfulness >= 0.7`
- `answer_relevancy >= 0.7`

If both pass, the model is automatically registered and promoted:
```
None → Staging → Production
```
Previous Production versions are archived automatically.

## Project Structure

```
llm-mlops-pipeline/
├── src/
│   ├── config.py          # Centralized config from env vars
│   ├── evaluate.py        # RAGAS eval + MLflow/W&B logging
│   ├── model_registry.py  # Stage transitions (staging → production)
│   └── serve.py           # FastAPI serving endpoint
├── experiments/
│   └── run_experiment.py  # Experiment runner with sweep support
├── tests/
│   └── test_evaluate.py   # Unit tests (mocked, CI-safe)
├── .github/workflows/
│   └── ci.yml             # GitHub Actions pipeline
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

## CI/CD Pipeline (GitHub Actions)

| Job | Trigger | What it does |
|---|---|---|
| Unit Tests | All pushes/PRs | Runs `pytest` with mocked APIs |
| Lint | All pushes/PRs | `ruff` code quality check |
| Docker Build | After tests pass | Validates the image builds |
| Eval Suite | Push to `main` only | Runs real eval, logs to MLflow |

## Tech Stack

- **MLflow** — Experiment tracking, model registry, artifact store
- **RAGAS** — RAG pipeline evaluation metrics
- **Weights & Biases** — Experiment visualization and comparison
- **FastAPI** — Production model serving REST API
- **Docker** — Containerized deployment
- **GitHub Actions** — Automated CI/CD eval pipeline
