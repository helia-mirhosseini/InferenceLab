from collections.abc import Mapping

from pydantic import JsonValue

from inferencelab.adapters.base import ModelAdapter


class ModelNotFoundError(LookupError):
    """No adapter is registered for the requested model ID."""


class InferenceService:
    def __init__(self, adapters: Mapping[str, ModelAdapter]) -> None:
        self._adapters = dict(adapters)

    def model_ids(self) -> list[str]:
        return sorted(self._adapters)

    def predict(self, model_id: str, inputs: JsonValue) -> JsonValue:
        adapter = self._adapters.get(model_id)
        if adapter is None:
            raise ModelNotFoundError(model_id)
        return adapter.predict(inputs)
