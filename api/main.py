"""API layer: the single entry point for external clients.

Run:  uv run uvicorn api.main:app --host 0.0.0.0 --port 8000
Docs: http://localhost:8000/docs
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from api.errors import install_error_handlers
from api.routes_admin import router as admin_router
from api.routes_public import router as public_router
from api.services import Services, build_services
from core.config import Settings, get_settings

logger = logging.getLogger("api")

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


class NoCacheStaticFiles(StaticFiles):
    """Static files that browsers revalidate on every load, so an updated UI is never shown stale."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


def create_app(settings: Settings | None = None, services: Services | None = None) -> FastAPI:
    """App factory. Tests pass prebuilt `services` (fake models, in-memory Qdrant)."""
    settings = settings or (services.settings if services else get_settings())
    logging.basicConfig(level=settings.logging.level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if getattr(app.state, "services", None) is None:
            start = time.perf_counter()
            app.state.services = build_services(settings)
            logger.info("Models loaded in %.1fs", time.perf_counter() - start)
        yield

    app = FastAPI(
        title="Clothes visual search",
        version="0.1.0",
        description="Visual search of clothing in an online store catalog by a photo "
        "(YOLOv8-seg + multimodal embeddings + Qdrant).",
        lifespan=lifespan,
    )
    app.state.services = services
    install_error_handlers(app)

    @app.middleware("http")
    async def access_log(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        logger.info("%s %s -> %d (%.0f ms)", request.method, request.url.path, response.status_code,
                    (time.perf_counter() - start) * 1000)
        return response

    app.include_router(public_router)
    app.include_router(admin_router)

    # Web UI (PoC): a static page that only calls the public endpoints above.
    if WEB_DIR.is_dir():
        # The page lives at "/", its CSS/JS under "/assets"; "/ui" is kept as a redirect for old links.
        app.mount("/assets", NoCacheStaticFiles(directory=WEB_DIR), name="assets")

        @app.get("/", include_in_schema=False)
        def root():
            return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-cache"})

        @app.get("/ui", include_in_schema=False)
        @app.get("/ui/", include_in_schema=False)
        def old_ui():
            return RedirectResponse("/")

    return app


def __getattr__(name: str):
    # `uvicorn api.main:app` – build lazily so importing this module (e.g. in tests) loads no models.
    if name == "app":
        return create_app()
    raise AttributeError(name)
