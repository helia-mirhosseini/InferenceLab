# InferenceLab roadmap

## Day 1 · Backend foundation

- [x] Initialize the repository structure for a modular monolith.
- [x] Create and verify a local Python 3.12 virtual environment.
- [x] Install the Day 1 runtime and development dependencies.
- [x] Initialize FastAPI and register the API router.
- [x] Implement `GET /health` with a typed response.
- [x] Write the first automated API test.
- [x] Configure Ruff and `.gitignore`.
- [x] Verify pytest, Ruff, and the live Uvicorn server.
- [x] Re-run the Day 1 test and lint checks before starting Day 2.

## Day 2 · Model serving foundation

- [x] Define a typed adapter interface and register an `echo` adapter to exercise it locally.
- [x] Add an inference service that dispatches predictions by model ID.
- [x] Expose model discovery and prediction through FastAPI.
- [x] Test successful predictions, unknown models, and input validation.

## Day 3 · Recurrent Depth Transformer

- [x] Port the original inference architecture and load its trained checkpoint through the adapter interface.
- [x] Register the model when a checkpoint is configured and support CPU and Apple MPS selection.
- [x] Document the request contract and the path from the API to the recurrent loop.
- [x] Verify live HTTP predictions and compare logits against the original implementation on CPU and Apple MPS.

## Day 4 · CodeGen-350M with retrieval

- [x] Add a serving adapter for the merged student checkpoint, Jina encoder, FAISS index, and corpus.
- [x] Register CodeGen as an opt-in model and return completion text with the IDs used in its prompt.
- [x] Test prediction, retrieval, and request validation with local fixtures.
- [x] Add a public CodeGen-350M base-model demo with a reproducible index over the MBPP training split.
- [x] Verify live demo prediction and returned source IDs on CPU and Apple MPS.
- [ ] Run a prediction with the original student checkpoint and paired retrieval files once they are available.

## Planned milestones

- Integrate CT-UNet using the common adapter interface.
- Add CPU deployment with Docker Compose.
- Add PostgreSQL persistence using SQLAlchemy and Alembic.
- Add benchmarking and record results from actual runs with hardware and configuration details.
- Add Prometheus metrics, psutil resource monitoring, a React and TypeScript dashboard, and GitHub Actions checks as their prerequisites land.
