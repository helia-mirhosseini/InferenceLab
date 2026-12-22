import asyncio
from http import HTTPStatus
from pathlib import Path

import httpx
import pytest

from inferencelab.main import create_app


def test_serves_configured_recurrent_depth_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    from inferencelab.adapters.recurrent_transformer import RecurrentTransformer

    config = {
        "max_length": 9,
        "d_model": 8,
        "num_heads": 2,
        "dim_feedforward": 16,
        "dropout": 0.1,
    }
    model = RecurrentTransformer(**config)
    with torch.no_grad():
        model.classifier.weight.zero_()
        model.classifier.bias.copy_(torch.tensor([0.0, 1.0]))
    checkpoint = tmp_path / "recurrent.pt"
    torch.save({"config": config, "model_state_dict": model.state_dict()}, checkpoint)
    monkeypatch.setenv("INFERENCELAB_RDT_CHECKPOINT", str(checkpoint))
    monkeypatch.setenv("INFERENCELAB_RDT_DEVICE", "cpu")

    async def exercise_api() -> None:
        model_id = "recurrent-depth-transformer"
        path = f"/models/{model_id}/predict"
        transport = httpx.ASGITransport(app=create_app())
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            models = await client.get("/models")
            assert models.json() == {"models": ["echo", model_id]}

            prediction = await client.post(path, json={"inputs": {"sequence": "()"}})
            assert prediction.status_code == HTTPStatus.OK
            assert prediction.json() == {
                "model_id": model_id,
                "output": {"label": "balanced", "num_loops": 2},
            }

            for inputs in (
                {"sequence": "()\n"},
                {"sequence": "()", "num_loops": 9},
                {"sequence": "()", "num_loops": True},
                {"sequence": "()" * 5},
            ):
                response = await client.post(path, json={"inputs": inputs})
                assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY

    asyncio.run(exercise_api())
