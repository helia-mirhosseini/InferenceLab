# InferenceLab

InferenceLab is a self-hosted model serving, benchmarking, and monitoring platform in development. The FastAPI backend provides a liveness endpoint and serves predictions through registered model adapters.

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

## Try the serving API

```sh
curl http://127.0.0.1:8000/models
curl -X POST http://127.0.0.1:8000/models/echo/predict \
  -H 'Content-Type: application/json' \
  -d '{"inputs":{"text":"hello"}}'
```

The first request lists registered model IDs. The second returns `{"model_id":"echo","output":{"text":"hello"}}`. The `echo` adapter returns its input unchanged so you can exercise the serving path without model weights. An unknown model ID returns HTTP 404. Invalid request bodies and adapter input errors return HTTP 422.

## Run the checks

With `.venv` activated, run the following commands from the repository root.

```sh
python -m pytest
ruff check .
ruff format --check .
```

## How the backend fits together

FastAPI runs as one deployable backend. Python packages define boundaries inside that process so model execution, persistence, and HTTP handling can evolve independently.

| Path | Responsibility |
| --- | --- |
| `inferencelab/main.py` | Creates the FastAPI app and registers its router. Uvicorn imports the `app` object from this module. |
| `inferencelab/api/health.py` | Owns the `GET /health` route and creates its response. |
| `inferencelab/schemas/health.py` | Defines the Pydantic response contract. FastAPI uses the return annotation to serialize the response and generate its OpenAPI schema. |
| `inferencelab/core/` | Reserved for shared configuration and application infrastructure. |
| `inferencelab/adapters/` | Defines the `ModelAdapter` contract and the `EchoAdapter` used to exercise it. |
| `inferencelab/services/inference.py` | Looks up an initialized adapter by model ID and calls its `predict` method. |
| `inferencelab/api/inference.py` | Exposes model discovery and prediction over HTTP, with request and response types in `schemas/inference.py`. |
| `inferencelab/db/` | Reserved for persistence models and database access. |
| `tests/test_health.py` | Sends a request to the assembled app in-process with HTTPX's ASGI transport and checks the status code and JSON contract. |
| `pyproject.toml` | Declares the supported Python version, runtime dependencies, development extra, pytest discovery, and Ruff rules. |
| `.gitignore` | Excludes local environments, generated files, and local configuration from version control. |
| `ROADMAP.md` | Records completed work and planned milestones. |

Each `__init__.py` marks a Python package and describes its responsibility. The health route reports API liveness only. Database connectivity and model readiness are separate checks that can be introduced when those components exist.

To integrate a model, implement `predict(inputs)` on an adapter and register an initialized instance under a model ID in `main.py`. The adapter validates model-specific input, converts it to the model's native format, and returns JSON-compatible output. The synchronous prediction route runs in FastAPI's worker thread pool so a blocking model call does not occupy the event-loop thread.
