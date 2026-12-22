from fastapi import FastAPI

from inferencelab.adapters.echo import EchoAdapter
from inferencelab.api.health import router as health_router
from inferencelab.api.inference import create_inference_router
from inferencelab.services.inference import InferenceService

app = FastAPI(title="InferenceLab")
app.include_router(health_router)
app.include_router(create_inference_router(InferenceService({"echo": EchoAdapter()})))
