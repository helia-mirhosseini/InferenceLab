from pathlib import Path

import torch
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from inferencelab.adapters.base import ModelInputError
from inferencelab.adapters.recurrent_transformer import RecurrentTransformer

_TOKEN_IDS = {"(": 2, ")": 3}


class RecurrentDepthInput(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    sequence: str = Field(min_length=1, max_length=128, pattern=r"^[()]+$")
    num_loops: int = Field(default=2, ge=1, le=8)


class RecurrentDepthAdapter:
    def __init__(
        self, model: RecurrentTransformer, max_length: int, device: torch.device
    ) -> None:
        self._model = model.to(device).eval()
        self._max_length = max_length
        self._device = device

    @classmethod
    def from_checkpoint(
        cls, path: Path, device_name: str = "auto"
    ) -> "RecurrentDepthAdapter":
        if device_name == "auto":
            device_name = "mps" if torch.backends.mps.is_available() else "cpu"
        if device_name not in {"cpu", "mps"}:
            raise ValueError("INFERENCELAB_RDT_DEVICE must be auto, cpu, or mps")
        if device_name == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError(
                "MPS was requested for Recurrent Depth but is unavailable"
            )

        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        model = RecurrentTransformer(
            max_length=config["max_length"],
            d_model=config["d_model"],
            num_heads=config["num_heads"],
            dim_feedforward=config["dim_feedforward"],
            dropout=config["dropout"],
        )
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        return cls(model, config["max_length"], torch.device(device_name))

    def predict(self, inputs: JsonValue) -> JsonValue:
        try:
            request = RecurrentDepthInput.model_validate(inputs)
        except ValidationError as error:
            raise ModelInputError(
                "Expected a sequence of 1–128 parentheses and an optional "
                "integer num_loops between 1 and 8"
            ) from error

        token_ids = [1, *(_TOKEN_IDS[character] for character in request.sequence)]
        if len(token_ids) > self._max_length:
            raise ModelInputError(
                f"This checkpoint accepts at most {self._max_length - 1} parentheses"
            )
        padding = self._max_length - len(token_ids)
        ids = torch.tensor([token_ids + [0] * padding], device=self._device)
        mask = torch.tensor([[1] * len(token_ids) + [0] * padding], device=self._device)
        with torch.inference_mode():
            logits = self._model(ids, mask, request.num_loops)
            predicted_class = logits.argmax(dim=-1).item()

        return {
            "label": "balanced" if predicted_class == 1 else "unbalanced",
            "num_loops": request.num_loops,
        }
