# InferenceLab

InferenceLab is a self-hosted model serving, benchmarking, and monitoring platform in development. The Day 1 backend provides a FastAPI service with a liveness endpoint.

## Run locally

Use Python 3.12. From the repository root, create an isolated environment and install the project with its development tools.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m uvicorn inferencelab.main:app --host 127.0.0.1 --port 8000
```

If `.venv` already exists, start at the activation step. The editable install makes changes to the Python source available without reinstalling the package.

In another terminal, run `curl -i http://127.0.0.1:8000/health`. Expect HTTP 200 and the JSON body `{"status":"ok"}`. Open the [interactive API documentation](http://127.0.0.1:8000/docs) while the server is running.

## Run the checks

With `.venv` activated, run the following commands from the repository root.

```sh
python -m pytest
ruff check .
ruff format --check .
```

## How Day 1 fits together

FastAPI runs as one deployable backend. Python packages define boundaries inside that process so model execution, persistence, and HTTP handling can evolve independently.

| Path | Responsibility |
| --- | --- |
| `inferencelab/main.py` | Creates the FastAPI app and registers its router. Uvicorn imports the `app` object from this module. |
| `inferencelab/api/health.py` | Owns the `GET /health` route and creates its response. |
| `inferencelab/schemas/health.py` | Defines the Pydantic response contract. FastAPI uses the return annotation to serialize the response and generate its OpenAPI schema. |
| `inferencelab/core/` | Reserved for shared configuration and application infrastructure. |
| `inferencelab/adapters/` | Reserved for wrapping model implementations behind a common interface. |
| `inferencelab/services/` | Reserved for inference, benchmarking, and monitoring workflows. |
| `inferencelab/db/` | Reserved for persistence models and database access. |
| `tests/test_health.py` | Sends a request to the assembled app in-process with HTTPX's ASGI transport and checks the status code and JSON contract. |
| `pyproject.toml` | Declares the supported Python version, runtime dependencies, development extra, pytest discovery, and Ruff rules. |
| `.gitignore` | Excludes local environments, generated files, and local configuration from version control. |
| `ROADMAP.md` | Records the Day 1 checklist, the review gate, and planned milestones. |

Each `__init__.py` marks a Python package and describes its responsibility. The health route reports API liveness only. Database connectivity and model readiness are separate checks that can be introduced when those components exist.
