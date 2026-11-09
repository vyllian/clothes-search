"""Uniform JSON errors: {"error": "<code>", "detail": "<explanation>"}.

400 – unsupported/corrupted/too large image, invalid parameters or filters
401 – missing or invalid API key
404 – product (or cached image_id) not found
409 – product already exists
503 – Qdrant unavailable
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from core.image_io import ImageValidationError
from core.indexer import CollectionMismatchError
from core.search import FilterError, SearchUnavailableError

logger = logging.getLogger(__name__)


class ApiError(Exception):
    def __init__(self, status_code: int, error: str, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.error = error
        self.detail = detail


def _json(status: int, error: str, detail) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": error, "detail": detail})


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError):
        return _json(exc.status_code, exc.error, exc.detail)

    @app.exception_handler(ImageValidationError)
    async def _image_error(_: Request, exc: ImageValidationError):
        return _json(400, "invalid_image", str(exc))

    @app.exception_handler(FilterError)
    async def _filter_error(_: Request, exc: FilterError):
        return _json(400, "invalid_filters", str(exc))

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError):
        details = [
            {"field": ".".join(str(p) for p in e.get("loc", ()) if p != "body"), "message": e.get("msg")}
            for e in exc.errors()
        ]
        return _json(400, "invalid_request", details)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_: Request, exc: StarletteHTTPException):
        return _json(exc.status_code, "http_error", exc.detail)

    @app.exception_handler(SearchUnavailableError)
    async def _search_unavailable(_: Request, exc: SearchUnavailableError):
        return _json(503, "vector_db_unavailable", str(exc))

    @app.exception_handler(ResponseHandlingException)
    async def _qdrant_down(_: Request, exc: ResponseHandlingException):
        return _json(503, "vector_db_unavailable", f"Qdrant unavailable: {exc}")

    @app.exception_handler(UnexpectedResponse)
    async def _qdrant_error(_: Request, exc: UnexpectedResponse):
        logger.error("Unexpected Qdrant response: %s", exc)
        return _json(503, "vector_db_error", f"Qdrant error: {exc.status_code} {exc.reason_phrase}")

    @app.exception_handler(CollectionMismatchError)
    async def _collection_mismatch(_: Request, exc: CollectionMismatchError):
        return _json(503, "collection_mismatch", str(exc))

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception):
        logger.exception("Unhandled error")
        return _json(500, "internal_error", "Internal server error")
