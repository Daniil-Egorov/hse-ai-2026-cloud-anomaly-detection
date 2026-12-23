import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import jwt
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from service.config import Settings
from service.db import User
from service.main import create_app
from service.security import passwords
from service.bootstrap import main as bootstrap


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'api.db'}")
    monkeypatch.setenv("JWT_SECRET", "test-secret-for-tests-only-0123456789")
    monkeypatch.setenv("ADMIN_PASSWORD", "test-admin-password")
    config = Config("alembic.ini")
    command.upgrade(config, "head")
    command.upgrade(config, "head")
    bootstrap()
    bootstrap()
    settings = Settings()
    engine = create_engine(settings.database_url)
    with Session(engine) as db:
        db.add(User(username="reader", password_hash=passwords.hash("reader-password"), role="user"))
        db.commit()
    with TestClient(create_app(settings)) as client:
        yield client
    engine.dispose()
    command.downgrade(config, "base")
    command.upgrade(config, "head")


def auth(client, username="admin", password="test-admin-password"):
    r = client.post("/auth/token", json={"username": username, "password": password})
    assert r.status_code == 200
    return {"Authorization": "Bearer " + r.json()["access_token"]}


def test_info_health_and_openapi(client):
    assert client.get("/info").status_code == 200
    assert client.get("/health").json() == {"status": "ready"}
    assert client.get("/openapi.json").json()["paths"]["/forward"]["post"]["security"]
    assert client.get("/docs").status_code == 200


def test_real_inference_history_stats_and_isolation(client):
    headers = auth(client)
    body = json.loads(Path("examples/forward.json").read_text())
    r = client.post("/forward", json=body, headers=headers)
    assert r.status_code == 201, r.text
    expected = json.loads(Path("examples/expected.json").read_text())
    assert [r["score"] for r in r.json()] == pytest.approx(expected["scores"], abs=1e-12)
    assert len({r["is_anomaly"] for r in r.json()}) == 2
    history = client.get("/history?limit=1&offset=1", headers=headers).json()
    assert history["total"] == 2 and len(history["items"]) == 1
    assert client.get("/history?anomaly=true", headers=headers).json()["total"] == 1
    reader = auth(client, "reader", "reader-password")
    assert client.get("/history", headers=reader).json()["total"] == 0
    stats = client.get("/stats", headers=headers).json()
    assert stats["requests"] == 1 and stats["blocks"] == 2
    assert 0 < stats["p50_ms"] <= stats["p95_ms"] <= stats["p99_ms"]
    assert client.delete("/history", headers=reader).status_code == 403
    assert client.delete("/history", headers=headers).json()["deleted"] == 2
    assert client.get("/history", headers=headers).json()["total"] == 0


def test_jwt_validation_and_atomic_batch(client):
    assert client.get("/history").status_code == 401
    assert client.post("/auth/token", json={"username": "admin", "password": "wrong"}).status_code == 401
    headers = auth(client)
    assert client.post("/forward", json={"blocks": []}, headers=headers).status_code == 422
    assert client.get("/history?limit=0", headers=headers).status_code == 422
    body = json.loads(Path("examples/forward.json").read_text())
    assert client.post("/forward", json={"blocks": [body["blocks"][0]] * 2}, headers=headers).status_code == 400
    body["blocks"][1]["logs"] = ["broken header"]
    assert client.post("/forward", json=body, headers=headers).status_code == 400
    assert client.get("/history", headers=headers).json()["total"] == 0
    now = datetime.now(timezone.utc)
    token = jwt.encode(
        {"sub": "1", "iat": now - timedelta(hours=2), "exp": now - timedelta(hours=1)},
        "test-secret-for-tests-only-0123456789",
        algorithm="HS256",
    )
    assert client.get("/history", headers={"Authorization": "Bearer " + token}).status_code == 401
    token = jwt.encode(
        {"sub": "1", "iat": now, "exp": now + timedelta(hours=1)},
        "different-secret-that-is-long-enough",
        algorithm="HS256",
    )
    assert client.get("/history", headers={"Authorization": "Bearer " + token}).status_code == 401


def test_research_registry_and_comparison(client):
    headers = auth(client)
    assert client.get("/models", headers=headers).json()[0]["test_f2"] > 0.99
    assert client.get("/experiments", headers=headers).json()["total"] == 34
    results = client.get(
        "/models/compare",
        params={"stage": "test", "protocol_id": "wtislve_outer_test_f2_v1", "evaluation_scope": "outer_test"},
        headers=headers,
    ).json()
    assert len(results) == 1 and results[0]["stage"] == "test"
    assert client.get("/experiments/not-found/metrics", headers=headers).status_code == 404
    key = results[0]["id"]
    assert client.get(f"/experiments/{key}/metrics", headers=headers).json()["fbeta"] == results[0]["fbeta"]


def test_scope_separation_and_block_id_limit(client):
    headers = auth(client)
    params = {"stage": "reference", "protocol_id": "degorov42_5fold_cv_v1"}
    assert client.get("/models/compare", params=params, headers=headers).status_code == 422
    for scope, count in [("cv_mean", 1), ("oof_pooled", 4)]:
        rows = client.get("/models/compare", params={**params, "evaluation_scope": scope}, headers=headers).json()
        assert len(rows) == count
        assert all(row["evaluation_scope"] == scope for row in rows)
    body = {"blocks": [{"block_id": "blk_" + "1" * 101, "logs": ["unused"]}]}
    assert client.post("/forward", json=body, headers=headers).status_code == 422


def test_statistics_failure_rolls_back_predictions(client):
    from sqlalchemy import event
    from sqlalchemy.exc import SQLAlchemyError
    from service.db import RequestLog

    headers = auth(client)

    def fail_insert(*args):
        raise SQLAlchemyError("Simulated statistics persistence failure")

    event.listen(RequestLog, "before_insert", fail_insert)
    try:
        response = client.post("/forward", json=json.loads(Path("examples/forward.json").read_text()), headers=headers)
        assert response.status_code == 503
        assert response.json() == {"detail": "Database operation failed"}
    finally:
        event.remove(RequestLog, "before_insert", fail_insert)
    assert client.get("/history", headers=headers).json()["total"] == 0
    assert client.get("/stats", headers=headers).json()["requests"] == 0
