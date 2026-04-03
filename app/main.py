"""FastAPI application factory with middleware and lifespan."""

import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.v1.router import api_router
from app.core.config import settings
from app.core.errors import AppException
from app.core.logging import get_correlation_id, set_correlation_id, setup_logging
from app.db.session import close_engine

logger = structlog.get_logger()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    # Startup
    setup_logging(settings.environment)
    logger.info(
        "starting",
        app=settings.app_name,
        environment=settings.environment,
        pipeline=settings.enable_pipeline,
        execution=settings.enable_execution,
    )
    yield
    # Shutdown
    await close_engine()
    logger.info("shutdown_complete")


def create_app() -> FastAPI:
    application = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        docs_url="/docs" if settings.debug else None,
        redoc_url="/redoc" if settings.debug else None,
        lifespan=lifespan,
    )

    # CORS
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Correlation ID middleware
    @application.middleware("http")
    async def correlation_id_middleware(
        request: Request, call_next  # type: ignore[no-untyped-def]
    ) -> JSONResponse:
        cid = request.headers.get(
            "X-Correlation-ID", str(uuid.uuid4())
        )
        set_correlation_id(cid)
        response = await call_next(request)
        response.headers["X-Correlation-ID"] = cid
        return response

    # Global exception handlers
    @application.exception_handler(AppException)
    async def app_exception_handler(
        request: Request, exc: AppException
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "code": exc.code,
                "message": exc.message,
                "details": exc.details,
                "correlation_id": get_correlation_id(),
            },
        )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        logger.exception("unhandled_error", error=str(exc))
        return JSONResponse(
            status_code=500,
            content={
                "code": "INTERNAL_ERROR",
                "message": "An unexpected error occurred",
                "correlation_id": get_correlation_id(),
            },
        )

    # Routes
    application.include_router(api_router)

    return application


app = create_app()
