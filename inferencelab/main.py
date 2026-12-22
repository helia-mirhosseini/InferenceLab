import os
from pathlib import Path

from fastapi import FastAPI

from inferencelab.adapters.base import ModelAdapter
from inferencelab.adapters.echo import EchoAdapter
from inferencelab.api.health import router as health_router
from inferencelab.api.inference import create_inference_router
from inferencelab.services.inference import InferenceService


def create_app() -> FastAPI:
    adapters: dict[str, ModelAdapter] = {"echo": EchoAdapter()}
    checkpoint = os.environ.get("INFERENCELAB_RDT_CHECKPOINT")
    if checkpoint:
        from inferencelab.adapters.recurrent_depth import RecurrentDepthAdapter

        adapters["recurrent-depth-transformer"] = RecurrentDepthAdapter.from_checkpoint(
            Path(checkpoint).expanduser(),
            os.environ.get("INFERENCELAB_RDT_DEVICE", "auto"),
        )

    application = FastAPI(title="InferenceLab")
    application.include_router(health_router)
    application.include_router(create_inference_router(InferenceService(adapters)))
    return application


app = create_app()
