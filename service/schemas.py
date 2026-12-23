from datetime import datetime
from typing import Annotated
from pydantic import BaseModel, ConfigDict, Field


class Login(BaseModel):
    username: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=1, max_length=256)


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"


class Block(BaseModel):
    model_config = ConfigDict(extra="forbid")
    block_id: str = Field(pattern=r"^blk_-?[0-9]+$", max_length=100)
    logs: list[Annotated[str, Field(min_length=1, max_length=8192)]] = Field(min_length=1, max_length=1000)


class Forward(BaseModel):
    model_config = ConfigDict(extra="forbid")
    blocks: list[Block] = Field(min_length=1, max_length=32)


class PredictionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    block_id: str
    score: float
    threshold: float
    is_anomaly: bool
    unknown_templates: int
    model_version: str
    created_at: datetime


class History(BaseModel):
    total: int
    items: list[PredictionOut]


class Info(BaseModel):
    purpose: str
    model_version: str
    input: str


class Health(BaseModel):
    status: str


class ModelInfo(BaseModel):
    version: str
    name: str
    threshold: float
    test_f2: float


class ExperimentOut(BaseModel):
    id: str
    author: str
    model: str
    feature_set: str
    stage: str
    protocol_id: str
    fbeta: float
    beta: float
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    average_precision: float | None = None
    roc_auc: float | None = None
    mcc: float | None = None
    balanced_accuracy: float | None = None
    threshold: float | None = None
    n_fit: int | None = None
    n_eval: int | None = None
    n_test: int | None = None
    test_reused: bool = False
    evaluation_scope: str
    parameters: dict[str, object] | None = None


class Experiments(BaseModel):
    total: int
    items: list[ExperimentOut]


class Stats(BaseModel):
    requests: int
    blocks: int
    anomalies: int
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None


class Deleted(BaseModel):
    deleted: int


class Error(BaseModel):
    detail: str
