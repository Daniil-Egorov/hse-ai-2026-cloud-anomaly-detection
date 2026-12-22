from contextlib import asynccontextmanager
import time
from fastapi import Request
from starlette.middleware.base import RequestResponseEndpoint
from starlette.responses import Response
from .db import RequestLog
from fastapi import FastAPI
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from .config import Settings
from .inference import Predictor
from .routes import router


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = create_engine(settings.database_url)
        app.state.settings = settings
        app.state.engine = engine
        app.state.sessions = sessionmaker(engine, expire_on_commit=False)
        app.state.predictor = Predictor(settings.artifact_dir)
        try:
            yield
        finally:
            engine.dispose()

    app = FastAPI(title="HDFS block anomaly service", version="1.0.0", lifespan=lifespan)

    @app.middleware("http")
    async def record_latency(request: Request, call_next: RequestResponseEndpoint) -> Response:
        start = time.perf_counter()
        response = await call_next(request)
        if response.status_code == 201 and hasattr(request.state, "forward_user_id"):
            with request.app.state.sessions() as db:
                db.add(
                    RequestLog(
                        user_id=request.state.forward_user_id,
                        blocks=request.state.forward_blocks,
                        seconds=time.perf_counter() - start,
                    )
                )
                db.commit()
        return response

    app.include_router(router)
    return app
