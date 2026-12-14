from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Response body for the API liveness check."""

    status: Literal["ok"]
