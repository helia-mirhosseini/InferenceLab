from fastapi import APIRouter

from inferencelab.schemas.health import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health")
async def health() -> HealthResponse:
    """Report that the API process is responding."""
    return HealthResponse(status="ok")
