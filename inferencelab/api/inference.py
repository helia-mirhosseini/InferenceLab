from http import HTTPStatus

from fastapi import APIRouter, HTTPException

from inferencelab.adapters.base import ModelInputError
from inferencelab.schemas.inference import (
    InferenceRequest,
    InferenceResponse,
    ModelListResponse,
)
from inferencelab.services.inference import InferenceService, ModelNotFoundError


def create_inference_router(service: InferenceService) -> APIRouter:
    router = APIRouter(prefix="/models", tags=["models"])

    @router.get("")
    def list_models() -> ModelListResponse:
        return ModelListResponse(models=service.model_ids())

    @router.post("/{model_id}/predict")
    def predict(model_id: str, request: InferenceRequest) -> InferenceResponse:
        try:
            output = service.predict(model_id, request.inputs)
        except ModelNotFoundError as error:
            raise HTTPException(
                status_code=HTTPStatus.NOT_FOUND,
                detail="Model not found",
            ) from error
        except ModelInputError as error:
            raise HTTPException(
                status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
                detail=str(error),
            ) from error
        return InferenceResponse(model_id=model_id, output=output)

    return router
