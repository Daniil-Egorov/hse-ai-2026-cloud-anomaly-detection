from contextlib import asynccontextmanager
import time
from fastapi import Request
from starlette.middleware.base import RequestResponseEndpoint
from starlette.responses import Response
from sqlalchemy.exc import SQLAlchemyError
from starlette.responses import JSONResponse
import logging

from fastapi import FastAPI
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from .config import Settings
from .inference import Predictor
from .routes import router

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = create_engine(settings.database_url)
        app.state.settings = settings
        app.state.engine = engine
        app.state.sessions = sessionmaker(engine, expire_on_commit=False)
        try:
            app.state.predictor = Predictor(settings.artifact_dir)
            yield
        finally:
            engine.dispose()

    app = FastAPI(title="HDFS block anomaly service", version="1.0.0", lifespan=lifespan)

    @app.middleware("http")
    async def record_start(request: Request, call_next: RequestResponseEndpoint) -> Response:
        request.state.started_at = time.perf_counter()
        return await call_next(request)

    @app.exception_handler(SQLAlchemyError)
    async def database_error(request: Request, exc: SQLAlchemyError) -> JSONResponse:
        logger.exception("Database operation failed", exc_info=exc)
        return JSONResponse(status_code=503, content={"detail": "Database operation failed"})

    app.include_router(router)
    return app
