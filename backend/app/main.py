"""FastAPI application entrypoint with startup model loading and CORS."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.api.routes import router as api_router
from backend.app.core.config import settings
from backend.app.core.logging_config import logger
from backend.app.db.database import init_db
from backend.app.services.model_registry import model_registry


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize SQLite schema and load trained ML pipelines once on startup."""
    init_db()
    if not model_registry.loaded:
        model_registry.load()
    logger.info("JobShield AI backend startup complete.")
    yield
    logger.info("JobShield AI backend shutdown.")


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description="Explainable Machine Learning Fake Job Posting Detection API",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.error("unhandled_error path=%s err_type=%s", request.url.path, type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error while processing request."},
        )

    app.include_router(api_router)
    return app


app = create_app()
