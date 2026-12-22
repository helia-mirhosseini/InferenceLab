from typing import Protocol

from pydantic import JsonValue


class ModelInputError(ValueError):
    """The input does not satisfy the selected adapter's contract."""


class ModelAdapter(Protocol):
    """Run an initialized model on JSON-compatible input."""

    def predict(self, inputs: JsonValue) -> JsonValue: ...
