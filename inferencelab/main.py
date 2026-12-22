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

    codegen_models = (
        (
            "INFERENCELAB_CODEGEN_ARTIFACTS",
            "codegen-350m-rag",
            "student_codegen350M_merged",
        ),
        (
            "INFERENCELAB_CODEGEN_BASE_ARTIFACTS",
            "codegen-350m-base-rag",
            "codegen-350m-multi",
        ),
    )
    for variable, model_id, model_directory in codegen_models:
        artifacts = os.environ.get(variable)
        if not artifacts:
            continue
        from inferencelab.adapters.codegen_rag import CodeGenRagAdapter

        adapters[model_id] = CodeGenRagAdapter.from_artifacts(
            Path(artifacts).expanduser(),
            os.environ.get("INFERENCELAB_CODEGEN_DEVICE", "auto"),
            model_directory=model_directory,
        )

    application = FastAPI(title="InferenceLab")
    application.include_router(health_router)
    application.include_router(create_inference_router(InferenceService(adapters)))
    return application


app = create_app()
