"""Database operations; routes only translate HTTP requests and responses."""

import time
from sqlalchemy import delete, func, select, text
from sqlalchemy.orm import Session
from .db import Experiment, Prediction, RequestLog, User


def ready(db: Session) -> None:
    db.execute(text("SELECT 1"))
    db.execute(select(User.id).limit(1))


def save_predictions(db: Session, records: list[Prediction], started_at: float) -> None:
    db.add_all(records)
    db.flush()
    db.add(RequestLog(user_id=records[0].user_id, seconds=time.perf_counter() - started_at, blocks=len(records)))
    db.commit()


def history(
    db: Session, user_id: int, limit: int, offset: int, anomaly: bool | None, block_id: str | None
) -> tuple[int, list[Prediction]]:
    query = select(Prediction).where(Prediction.user_id == user_id)
    if anomaly is not None:
        query = query.where(Prediction.is_anomaly == anomaly)
    if block_id is not None:
        query = query.where(Prediction.block_id == block_id)
    total = db.scalar(select(func.count()).select_from(query.subquery())) or 0
    rows = list(db.scalars(query.order_by(Prediction.id.desc()).offset(offset).limit(limit)))
    return total, rows


def clear_history(db: Session, user_id: int) -> int:
    count = db.scalar(select(func.count()).select_from(Prediction).where(Prediction.user_id == user_id)) or 0
    db.execute(delete(Prediction).where(Prediction.user_id == user_id))
    db.execute(delete(RequestLog).where(RequestLog.user_id == user_id))
    db.commit()
    return count


def statistics(db: Session, user_id: int) -> tuple[list[float], int, int]:
    durations = list(db.scalars(select(RequestLog.seconds).where(RequestLog.user_id == user_id)))
    blocks = db.scalar(select(func.count()).select_from(Prediction).where(Prediction.user_id == user_id)) or 0
    anomalies = (
        db.scalar(
            select(func.count())
            .select_from(Prediction)
            .where(Prediction.user_id == user_id, Prediction.is_anomaly.is_(True))
        )
        or 0
    )
    return durations, blocks, anomalies


def experiments(db: Session, limit: int, offset: int, stage: str | None) -> tuple[int, list[Experiment]]:
    query = select(Experiment)
    if stage is not None:
        query = query.where(Experiment.stage == stage)
    total = db.scalar(select(func.count()).select_from(query.subquery())) or 0
    return total, list(db.scalars(query.order_by(Experiment.id).offset(offset).limit(limit)))


def experiment(db: Session, key: str) -> Experiment | None:
    return db.get(Experiment, key)


def comparison(db: Session, protocol: str, stage: str, scope: str) -> list[Experiment]:
    return [
        row
        for row in db.scalars(select(Experiment).where(Experiment.stage == stage))
        if row.payload["protocol_id"] == protocol and row.payload["evaluation_scope"] == scope
    ]
