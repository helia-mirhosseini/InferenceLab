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
- [ ] Review Day 1 together before starting Day 2.

## Planned milestones

- Define a common adapter interface and integrate Recurrent Depth Transformer, CodeGen-350M with RAG, and CT-UNet in that order.
- Support native PyTorch MPS inference on Apple Silicon and CPU deployment with Docker Compose.
- Add PostgreSQL persistence using SQLAlchemy and Alembic.
- Add benchmarking and record results from actual runs with hardware and configuration details.
- Add Prometheus metrics, psutil resource monitoring, a React and TypeScript dashboard, and GitHub Actions checks as their prerequisites land.
