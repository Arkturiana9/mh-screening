"""Интеграционные тесты API: настоящий FastAPI и SQLite, модель — заглушка."""
import sqlite3

import pytest
from fastapi.testclient import TestClient

from app import db
from app.main import create_app

NORMAL = (0.01, 0.02, 0.95, 0.02)


def rows(client):
    con = sqlite3.connect(client.app.state.db_path)
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute("SELECT * FROM requests ORDER BY id")]
    finally:
        con.close()


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["threshold"] == pytest.approx(0.9259)
    assert body["model_fold"] == 2
    assert body["n_records"] == 0


def test_index_page(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]


def test_predict_disorder(client):
    r = client.post("/predict", json={"text": "Мне очень плохо, ничего не радует"})
    assert r.status_code == 200
    body = r.json()
    assert body["class"] == "Depression"
    assert body["is_disorder"] is True
    assert body["risk_score"] == pytest.approx(0.95)
    assert set(body["probabilities"]) == {"Anxiety", "Depression", "Normal", "Suicidal"}
    assert isinstance(body["id"], int)
    assert body["n_tokens"] > 0
    assert body["truncated"] is False


def test_predict_normal(make_client):
    c = make_client(probs=NORMAL)
    body = c.post("/predict", json={"text": "Сегодня гуляли в парке"}).json()
    assert body["class"] == "Normal"
    assert body["is_disorder"] is False


def test_text_is_stripped_before_model(client):
    client.post("/predict", json={"text": "   привет   "})
    assert client.app.state.model.calls[-1] == "привет"


@pytest.mark.parametrize("payload, code", [
    ({"text": "   "}, 400),
    ({"text": ""}, 400),
    ({"text": "а" * 5000}, 200),
    ({"text": "а" * 5001}, 422),
    ({}, 422),
    ({"text": 123}, 422),
])
def test_predict_validation(client, payload, code):
    assert client.post("/predict", json=payload).status_code == code


def test_request_is_logged_without_text_by_default(client):
    client.post("/predict", json={"text": "тестовый текст"})
    saved = rows(client)
    assert len(saved) == 1
    assert saved[0]["text"] is None
    assert saved[0]["class"] == "Depression"
    assert saved[0]["text_chars"] == len("тестовый текст")
    assert client.get("/health").json()["n_records"] == 1


def test_text_saved_when_enabled(make_client):
    c = make_client(env={"SAVE_TEXT": "1"})
    c.post("/predict", json={"text": "сохрани меня"})
    assert rows(c)[0]["text"] == "сохрани меня"


def test_feedback_saved(client):
    rid = client.post("/predict", json={"text": "текст"}).json()["id"]
    r = client.post("/feedback", json={"id": rid, "verdict": "disagree"})
    assert r.status_code == 200
    saved = rows(client)[0]
    assert saved["feedback"] == "disagree"
    assert saved["feedback_at"] is not None


def test_feedback_unknown_id(client):
    assert client.post("/feedback", json={"id": 999, "verdict": "agree"}).status_code == 404


def test_feedback_bad_verdict(client):
    assert client.post("/feedback", json={"id": 1, "verdict": "maybe"}).status_code == 422


def test_db_error_does_not_break_response(client, monkeypatch):
    def broken(*_args, **_kwargs):
        raise sqlite3.OperationalError("disk is full")

    monkeypatch.setattr(db, "insert_request", broken)
    r = client.post("/predict", json={"text": "текст"})
    assert r.status_code == 200
    assert r.json()["id"] is None


def test_service_without_model(make_client, tmp_path):
    c = make_client(no_model=True, env={"MH_REQUIRE_MODEL": "0", "MH_MODEL_DIR": str(tmp_path / "empty")})
    r = c.get("/health")
    assert r.status_code == 503
    assert r.json()["status"] == "no_model"
    assert c.post("/predict", json={"text": "текст"}).status_code == 503


def test_startup_fails_without_model_when_required(tmp_path, monkeypatch):
    monkeypatch.setenv("MH_REQUIRE_MODEL", "1")
    monkeypatch.setenv("MH_MODEL_DIR", str(tmp_path / "empty"))
    app = create_app(model=None, db_path=str(tmp_path / "t.sqlite"))
    with pytest.raises(Exception):
        with TestClient(app):
            pass
