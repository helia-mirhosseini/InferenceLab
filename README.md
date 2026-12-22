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

## Serve Recurrent Depth Transformer

Install the optional PyTorch dependency and download the original trained checkpoint from [recurrent-depth-demo](https://github.com/helia-mirhosseini/recurrent-depth-demo/tree/ddbcd44be22f88f83706170697127ea13964e259). If you already have `recurrent_best.pt`, use its path in the server command.

```sh
python -m pip install -e '.[recurrent-depth]'
mkdir -p artifacts
curl -fL -o artifacts/recurrent_best.pt \
  https://raw.githubusercontent.com/helia-mirhosseini/recurrent-depth-demo/ddbcd44be22f88f83706170697127ea13964e259/results/recurrent/recurrent_best.pt
INFERENCELAB_RDT_CHECKPOINT=artifacts/recurrent_best.pt \
  python -m uvicorn inferencelab.main:app --host 127.0.0.1 --port 8000
```

The app loads the checkpoint once per process and registers `recurrent-depth-transformer` in `GET /models`. Device selection defaults to `auto`, which uses Apple MPS when available and CPU otherwise. Set `INFERENCELAB_RDT_DEVICE=cpu` or `mps` before starting Uvicorn to select a device explicitly.

```sh
curl -X POST http://127.0.0.1:8000/models/recurrent-depth-transformer/predict \
  -H 'Content-Type: application/json' \
  -d '{"inputs":{"sequence":"((())())","num_loops":2}}'
```

The adapter accepts a string of 1–128 parentheses and an integer `num_loops` from 1 to 8. The default of 2 is a serving choice within the original training range. The response includes a predicted `label` of `balanced` or `unbalanced` and the loop count used.

The API passes `inputs` to `InferenceService`, which looks up the adapter by model ID. The adapter prepends the classification token and builds the padded token IDs and attention mask used by the original evaluator. The model runs the prelude once, repeats the shared block `num_loops` times, then runs the coda and classifies the first token. The adapter maps the predicted class to a JSON label and the API wraps it with the model ID.

## Serve CodeGen-350M with retrieval

The runnable demo serves [Salesforce's public CodeGen-350M-multi base checkpoint](https://huggingface.co/Salesforce/codegen-350M-multi) with a local index of the 374 [MBPP training tasks](https://github.com/google-research/google-research/blob/master/mbpp/README.md). Each indexed example includes the task description and its reference Python solution. The preparation script downloads the public weights, converts them to safetensors, and builds a normalized Jina embedding index using FAISS inner-product search.

```sh
python -m pip install -e '.[codegen-rag]'
export HF_HOME="$PWD/artifacts/huggingface"
export HF_HUB_DISABLE_XET=1
python scripts/prepare_codegen_demo.py
INFERENCELAB_CODEGEN_BASE_ARTIFACTS=artifacts/codegen-base-rag \
  python -m uvicorn inferencelab.main:app --host 127.0.0.1 --port 8000
```

The preparation step can be skipped when the local demo artifacts are already present. In another terminal, try a prediction.

```sh
curl -X POST http://127.0.0.1:8000/models/codegen-350m-base-rag/predict \
  -H 'Content-Type: application/json' \
  -d '{"inputs":{"instruction":"Write a Python function that returns the median of a list of integers.","max_new_tokens":100}}'
```

The inference service selects the CodeGen adapter by ID. The adapter embeds the instruction with Jina, queries FAISS for up to three neighbors, then looks up their examples in the corpus. It adds examples that fit to a context section while reserving space for the instruction and the requested output. CodeGen generates greedily from the augmented prompt. The API returns the generated `completion` and the `source_ids` of the examples included in its prompt.

Query embedding and FAISS search run locally on CPU. The generator uses MPS when available and CPU otherwise. Set `INFERENCELAB_CODEGEN_DEVICE=cpu` or `mps` to select explicitly.

### Use the distilled student checkpoint

The distilled model has its own endpoint, `POST /models/codegen-350m-rag/predict`. It requires the original exports from the [CodeGen distillation notebook](https://github.com/helia-mirhosseini/codegen-studen-350m-distill-rag/blob/f4e3b6f1713c5b04bf5059010eac479f13c66b9a/distill_codegen350M_light.ipynb). Keep the FAISS index and its corpus together because index rows refer to positions in that JSON array.

```text
artifacts/codegen-rag/
├── student_codegen350M_merged/   # model config, safetensors weights, tokenizer
├── rag_index.faiss
└── rag_corpus.json               # ordered array of {"id": ..., "text": ...} records
```

```sh
HF_HOME="$PWD/artifacts/huggingface" HF_HUB_DISABLE_XET=1 \
  INFERENCELAB_CODEGEN_ARTIFACTS=artifacts/codegen-rag \
  python -m uvicorn inferencelab.main:app --host 127.0.0.1 --port 8000
```

Both CodeGen configurations load their model and retrieval assets once per process. The first preparation or startup fetches the pinned Jina weights and model implementation from Hugging Face.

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
