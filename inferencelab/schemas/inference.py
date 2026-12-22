from pydantic import BaseModel, JsonValue


class ModelListResponse(BaseModel):
    models: list[str]


class InferenceRequest(BaseModel):
    inputs: JsonValue


class InferenceResponse(BaseModel):
    model_id: str
    output: JsonValue
