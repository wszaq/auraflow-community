"""Optional outbound webhook — POST a summary payload to a user-configured URL."""
from __future__ import annotations

import httpx


async def post(url: str, payload: dict) -> bool:
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            r = await client.post(url, json=payload)
            return r.status_code < 400
    except httpx.HTTPError:
        return False
