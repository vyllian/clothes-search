"""Security module: API-key check for administrative operations. Search endpoints are public."""

from __future__ import annotations

import secrets

from fastapi import Depends, Request
from fastapi.security import APIKeyHeader

from api.errors import ApiError

API_KEY_HEADER = "X-API-Key"
_header = APIKeyHeader(name=API_KEY_HEADER, auto_error=False, description="Required for admin operations")


def require_api_key(request: Request, key: str | None = Depends(_header)) -> None:
    expected = request.app.state.services.settings.api.api_key
    if not expected:
        raise ApiError(401, "admin_disabled", "Admin operations are disabled: no API key is configured (CS_API__API_KEY)")
    if not key:
        raise ApiError(401, "missing_api_key", f"Missing {API_KEY_HEADER} header")
    if not secrets.compare_digest(key.encode(), expected.encode()):
        raise ApiError(401, "invalid_api_key", "Invalid API key")
