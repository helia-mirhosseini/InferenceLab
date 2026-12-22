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

## Planned milestones

- Integrate Recurrent Depth Transformer, CodeGen-350M with RAG, and CT-UNet in that order using the common adapter interface.
- Support native PyTorch MPS inference on Apple Silicon and CPU deployment with Docker Compose.
- Add PostgreSQL persistence using SQLAlchemy and Alembic.
- Add benchmarking and record results from actual runs with hardware and configuration details.
- Add Prometheus metrics, psutil resource monitoring, a React and TypeScript dashboard, and GitHub Actions checks as their prerequisites land.
