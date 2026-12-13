from secrets import compare_digest
from typing import Annotated

from fastapi import HTTPException, Security
from fastapi.security import APIKeyHeader

from citylens.core.config import get_settings

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def verify_api_key(key: Annotated[str | None, Security(api_key_header)]) -> None:
    expected = get_settings().api_key
    if expected is None:
        return

    if key is None or not compare_digest(key.encode(), expected.get_secret_value().encode()):
        raise HTTPException(status_code=401, detail="Invalid API key")
