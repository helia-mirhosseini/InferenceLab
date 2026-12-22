import asyncio
from http import HTTPStatus

import httpx
from fastapi import FastAPI
from pydantic import JsonValue

from inferencelab.adapters.base import ModelInputError
from inferencelab.api.inference import create_inference_router
from inferencelab.main import app
from inferencelab.services.inference import InferenceService


def request(
    method: str, path: str, *, json: JsonValue = None, test_app: FastAPI = app
) -> httpx.Response:
    async def send() -> httpx.Response:
        transport = httpx.ASGITransport(app=test_app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            return await client.request(method, path, json=json)

    return asyncio.run(send())


def test_lists_registered_models() -> None:
    response = request("GET", "/models")

    assert response.status_code == HTTPStatus.OK
    assert response.json() == {"models": ["echo"]}


def test_routes_prediction_through_registered_adapter() -> None:
    inputs = {"text": "hello", "options": [True, 3, None]}
    response = request("POST", "/models/echo/predict", json={"inputs": inputs})

    assert response.status_code == HTTPStatus.OK
    assert response.json() == {"model_id": "echo", "output": inputs}


def test_unknown_model_returns_404() -> None:
    response = request("POST", "/models/unknown/predict", json={"inputs": "hello"})

    assert response.status_code == HTTPStatus.NOT_FOUND
    assert response.json() == {"detail": "Model not found"}


def test_missing_inputs_returns_422() -> None:
    response = request("POST", "/models/echo/predict", json={})

    assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY


def test_adapter_input_error_returns_422() -> None:
    class RejectingAdapter:
        def predict(self, inputs: JsonValue) -> JsonValue:
            raise ModelInputError("Expected a text prompt")

    test_app = FastAPI()
    test_app.include_router(
        create_inference_router(InferenceService({"text": RejectingAdapter()}))
    )
    response = request(
        "POST", "/models/text/predict", json={"inputs": 42}, test_app=test_app
    )

    assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY
    assert response.json() == {"detail": "Expected a text prompt"}
