import asyncio
from http import HTTPStatus

import httpx

from inferencelab.main import app


def test_health_reports_api_liveness() -> None:
    async def request_health() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            return await client.get("/health")

    response = asyncio.run(request_health())
    assert response.status_code == HTTPStatus.OK
    assert response.json() == {"status": "ok"}
