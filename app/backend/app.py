"""FastAPI application factory.

The scoring service is built once during application lifespan (startup)
and stored on ``app.state``; requests only read from it. Errors are
rendered as clean JSON envelopes — stack traces stay in server logs.
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.backend.alerts import AlertFeed
from app.backend.config import BackendSettings
from app.backend.logging_config import configure_logging
from app.backend.routes import router
from graphshield import __version__
from graphshield.inference import ScoringService

logger = logging.getLogger("graphshield.api")

_API_DESCRIPTION = """\
GraphShield AI — graph-based fraud detection (portfolio PoC, synthetic data).

Scores are produced by a heterogeneous graph neural network through the
*same* preprocessing pipeline used in training. Evidence items are
extracted from real graph facts with provenance; nothing is fabricated.
"""

# Stable machine-readable slugs for HTTP errors (the envelope is always
# ``{"error": <slug>, "detail": <human message>}``).
_STATUS_SLUGS: dict[int, str] = {
    404: "not_found",
    409: "conflict",
    422: "validation_error",
}


def create_app(settings: BackendSettings | None = None) -> FastAPI:
    """Build the API application.

    Args:
        settings: resolved settings; defaults to ``GRAPHSHEILD_*`` env vars.

    Returns:
        A configured FastAPI app (service loading happens on startup).
    """
    resolved = settings or BackendSettings.from_env()
    configure_logging(resolved.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logger.info(
            "loading scoring service (dataset=%s, artifacts=%s, device=%s)",
            resolved.dataset_dir,
            resolved.artifacts_dir,
            resolved.device,
        )
        service = ScoringService.load(
            resolved.dataset_dir,
            resolved.artifacts_dir,
            config_path=resolved.investigation_config,
            generation_config_path=resolved.generation_config,
            device=resolved.device,
        )
        app.state.scoring_service = service
        app.state.alert_feed = AlertFeed(Path(resolved.artifacts_dir) / "alerts")
        app.state.started_at = time.monotonic()
        logger.info(
            "scoring service ready: %d transactions scored",
            service.score_summary()["total_transactions"],
        )
        yield

    app = FastAPI(
        title="GraphShield AI API",
        version=__version__,
        description=_API_DESCRIPTION,
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(resolved.cors_origins),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)

    @app.exception_handler(StarletteHTTPException)
    async def on_http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        """Render HTTP errors in the same clean envelope as validation errors."""
        slug = _STATUS_SLUGS.get(exc.status_code, "http_error")
        return JSONResponse(status_code=exc.status_code, content={"error": slug, "detail": str(exc.detail)})

    @app.exception_handler(RequestValidationError)
    async def on_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        """Render schema violations as a clean 422 envelope (no raw echo)."""
        detail = [
            {"field": ".".join(str(part) for part in error["loc"]), "message": str(error["msg"])}
            for error in exc.errors()
        ]
        logger.warning("validation error on %s %s: %s", request.method, request.url.path, detail)
        return JSONResponse(status_code=422, content={"error": "validation_error", "detail": detail})

    @app.exception_handler(Exception)
    async def on_unhandled_error(request: Request, exc: Exception) -> JSONResponse:
        """Log the full traceback server-side; return a bare 500 envelope."""
        logger.error("unhandled error on %s %s", request.method, request.url.path, exc_info=exc)
        return JSONResponse(
            status_code=500,
            content={"error": "internal_error", "detail": "An internal error occurred."},
        )

    return app
