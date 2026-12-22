from pydantic import JsonValue


class EchoAdapter:
    """Exercise the serving pipeline without loading a trained model."""

    def predict(self, inputs: JsonValue) -> JsonValue:
        return inputs
