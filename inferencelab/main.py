from fastapi import FastAPI

from inferencelab.api.health import router as health_router

app = FastAPI(title="InferenceLab")
app.include_router(health_router)
