"""Общие фикстуры.

FakeModel — заглушка вместо ONNX-модели: в CI нет файла model.onnx (680 МБ).
У заглушки тот же интерфейс, что у настоящей модели: predict(), threshold, fold.
"""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import create_app

DISORDER = (0.02, 0.90, 0.05, 0.03)  # Anxiety, Depression, Normal, Suicidal -> risk 0.95
NORMAL = (0.01, 0.02, 0.95, 0.02)    # risk 0.05


class FakeModel:
    threshold = 0.9259
    fold = 2

    def __init__(self, probs=DISORDER):
        self.probs = np.array(probs, dtype=np.float64)
        self.calls = []

    def predict(self, text):
        self.calls.append(text)
        return self.probs, len(text.split()), False


@pytest.fixture
def make_client(tmp_path, monkeypatch):
    opened = []

    def _make(probs=DISORDER, env=None, no_model=False):
        for key, value in (env or {}).items():
            monkeypatch.setenv(key, value)
        model = None if no_model else FakeModel(probs)
        app = create_app(model=model, db_path=str(tmp_path / "test.sqlite"))
        client = TestClient(app)
        client.__enter__()  # запускает lifespan: создаётся база
        opened.append(client)
        return client

    yield _make
    for client in opened:
        client.__exit__(None, None, None)


@pytest.fixture
def client(make_client):
    return make_client()
