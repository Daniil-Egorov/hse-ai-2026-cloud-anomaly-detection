import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy.orm import Session
from .db import Experiment, Prediction, User
from . import repository
from .schemas import (
    Deleted,
    Error,
    ExperimentOut,
    Experiments,
    Forward,
    Health,
    History,
    Info,
    Login,
    ModelInfo,
    PredictionOut,
    Stats,
    Token,
)
from .security import administrator, current_user, find_user, issue_token, passwords, session

router = APIRouter(
    responses={
        400: {"model": Error, "description": "Invalid HDFS history or duplicate block IDs"},
        401: {"model": Error, "description": "Missing, invalid or expired credentials"},
        403: {"model": Error, "description": "Administrator role required"},
        404: {"model": Error, "description": "Experiment not found"},
        503: {"model": Error, "description": "Database unavailable or migrations missing"},
    }
)
DUMMY_HASH = passwords.hash("dummy-password-never-used")


@router.get("/info", response_model=Info)
def info(request: Request) -> Info:
    return Info(
        purpose="Classify complete HDFS block histories",
        model_version=request.app.state.predictor.version,
        input="JSON: blocks containing block_id and logs",
    )


@router.get("/health", response_model=Health)
def health(db: Session = Depends(session)) -> Health:
    try:
        repository.ready(db)
    except Exception:
        raise HTTPException(503, "Database unavailable or migrations missing") from None
    return Health(status="ready")


@router.post("/auth/token", response_model=Token)
def login(body: Login, request: Request, db: Session = Depends(session)) -> Token:
    user = find_user(db, body.username)
    valid = passwords.verify(body.password, user.password_hash if user else DUMMY_HASH)
    if not valid or user is None:
        raise HTTPException(401, "Invalid credentials", headers={"WWW-Authenticate": "Bearer"})
    return Token(access_token=issue_token(request, user))


@router.post("/forward", response_model=list[PredictionOut], status_code=201)
def forward(
    body: Forward, request: Request, user: User = Depends(current_user), db: Session = Depends(session)
) -> list[PredictionOut]:
    if len({b.block_id for b in body.blocks}) != len(body.blocks):
        raise HTTPException(400, "Duplicate block IDs in batch")
    predictor = request.app.state.predictor
    try:
        scores, unknown = predictor.score(body.blocks)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    records = [
        Prediction(
            user_id=user.id,
            block_id=block.block_id,
            score=score,
            threshold=predictor.threshold,
            is_anomaly=score >= predictor.threshold,
            unknown_templates=count,
            model_version=predictor.version,
        )
        for block, score, count in zip(body.blocks, scores, unknown, strict=True)
    ]
    repository.save_predictions(db, records)
    output = [PredictionOut.model_validate(row) for row in records]
    request.state.forward_user_id = user.id
    request.state.forward_blocks = len(records)
    return output


@router.get("/history", response_model=History)
def history(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    anomaly: bool | None = None,
    block_id: str | None = None,
    user: User = Depends(current_user),
    db: Session = Depends(session),
) -> History:
    total, rows = repository.history(db, user.id, limit, offset, anomaly, block_id)
    return History(total=total, items=[PredictionOut.model_validate(row) for row in rows])


@router.delete("/history", response_model=Deleted)
def clear_history(user: User = Depends(administrator), db: Session = Depends(session)) -> Deleted:
    return Deleted(deleted=repository.clear_history(db, user.id))


@router.get("/stats", response_model=Stats)
def stats(user: User = Depends(current_user), db: Session = Depends(session)) -> Stats:
    durations, blocks, anomalies = repository.statistics(db, user.id)
    q: list[float | None] = (
        [float(np.percentile(durations, p)) * 1000 for p in (50, 95, 99)] if durations else [None, None, None]
    )
    return Stats(requests=len(durations), blocks=blocks, anomalies=anomalies, p50_ms=q[0], p95_ms=q[1], p99_ms=q[2])


@router.get("/models", response_model=list[ModelInfo])
def models(request: Request, user: User = Depends(current_user)) -> list[ModelInfo]:
    p = request.app.state.predictor
    return [
        ModelInfo(
            version=p.version,
            name=p.manifest["model"],
            threshold=p.threshold,
            test_f2=p.manifest["test_metrics"]["fbeta"],
        )
    ]


@router.get("/experiments", response_model=Experiments)
def experiments(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    stage: str | None = None,
    user: User = Depends(current_user),
    db: Session = Depends(session),
) -> Experiments:
    total, rows = repository.experiments(db, limit, offset, stage)
    return Experiments(total=total, items=[experiment_out(row) for row in rows])


def experiment_out(row: Experiment) -> ExperimentOut:
    return ExperimentOut.model_validate(
        {**row.payload, "id": row.id, "parameters": row.payload.get("parameters", row.payload.get("best_params"))}
    )


@router.get("/experiments/{experiment_id}/metrics", response_model=ExperimentOut)
def experiment_metrics(
    experiment_id: str, user: User = Depends(current_user), db: Session = Depends(session)
) -> ExperimentOut:
    row = repository.experiment(db, experiment_id)
    if row is None:
        raise HTTPException(404, "Experiment not found")
    return experiment_out(row)


@router.get("/models/compare", response_model=list[ExperimentOut])
def compare(
    protocol_id: str, stage: str, user: User = Depends(current_user), db: Session = Depends(session)
) -> list[ExperimentOut]:
    rows = repository.comparison(db, protocol_id, stage)
    return sorted(
        [experiment_out(row) for row in rows if row.payload["protocol_id"] == protocol_id],
        key=lambda row: row.fbeta,
        reverse=True,
    )
