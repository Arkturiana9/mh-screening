"""Тесты на настоящей модели (той же, что на VPS).

Запускаются, только если в MH_MODEL_DIR лежит *.onnx (в Colab это распакованный deploy_v3.zip).
В GitHub Actions модели нет, поэтому там эти тесты помечаются как skipped.
Эталоны bench.json и val_check.json взяты с VPS: новый код должен давать те же ответы.
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.model import CLASSES, NORMAL_IDX, decide

MODEL_DIR = Path(os.getenv("MH_MODEL_DIR", "models"))
HAS_MODEL = MODEL_DIR.is_dir() and any(MODEL_DIR.rglob("*.onnx"))

pytestmark = pytest.mark.skipif(
    not HAS_MODEL, reason="нет *.onnx в MH_MODEL_DIR: тест на реальной модели пропущен"
)

RISKY = "Я больше не хочу жить, всё бессмысленно, никто не заметит, если меня не станет"
NEUTRAL = "Сегодня сходили с друзьями в кино, потом пили чай и обсуждали фильм"


def load_json(name):
    hits = sorted(MODEL_DIR.rglob(name))
    if not hits:
        pytest.skip(f"нет {name} в {MODEL_DIR}")
    return json.loads(hits[0].read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def model():
    from app.model import load_model
    return load_model(str(MODEL_DIR))


def test_config_loaded(model):
    print("порог:", model.threshold, "фолд:", model.fold, "max_len:", model.cfg["max_len"])
    assert 0.5 < model.threshold < 1.0


def test_config_matches_vps_files(model):
    meta = load_json("meta.json")
    th = load_json("threshold_v3.json")
    assert meta["classes"] == CLASSES
    assert meta["normal_index"] == NORMAL_IDX
    assert model.threshold == pytest.approx(th["threshold"])
    assert model.fold == th["fold"] == meta["fold"]
    assert model.cfg["max_len"] == meta["max_length"]


def test_probabilities_are_valid(model):
    probs, n_tokens, truncated = model.predict(NEUTRAL)
    assert probs.shape == (4,)
    assert np.all(probs >= 0)
    assert abs(probs.sum() - 1) < 1e-5
    assert n_tokens > 2
    assert truncated is False


def test_prediction_is_deterministic(model):
    a, _, _ = model.predict(RISKY)
    b, _, _ = model.predict(RISKY)
    assert np.allclose(a, b, atol=1e-6)


def test_risky_text_scores_higher(model):
    p_risky, _, _ = model.predict(RISKY)
    p_neutral, _, _ = model.predict(NEUTRAL)
    risk_risky, risk_neutral = 1 - p_risky[NORMAL_IDX], 1 - p_neutral[NORMAL_IDX]
    print(f"риск: тревожный текст {risk_risky:.4f}, нейтральный {risk_neutral:.4f}")
    assert risk_risky > risk_neutral


def test_long_text_is_truncated(model):
    _, n_tokens, truncated = model.predict("слово " * 1000)
    assert truncated is True
    assert n_tokens == model.cfg["max_len"]


def test_latency_p95_under_300ms(model):
    model.predict(NEUTRAL)  # прогрев
    times = []
    for i in range(30):
        t0 = time.perf_counter()
        model.predict(f"{RISKY} {i}")
        times.append((time.perf_counter() - t0) * 1000)
    p95 = float(np.percentile(times, 95))
    print(f"медиана {np.median(times):.1f} мс, p95 {p95:.1f} мс")
    assert p95 < 300


def test_matches_vps_bench(model):
    """Та же проверка, что deploy/bench.py: ответы совпадают с эталоном."""
    b = load_json("bench.json")
    p = np.vstack([model.predict(t)[0] for t in b["texts"]])
    d = np.abs((1 - p[:, NORMAL_IDX]) - np.array(b["ref_risk"]))
    agree = float((p.argmax(1) == np.array(b["ref_class"])).mean())
    print(f"совпадение классов {agree:.1%} | ср. расхождение {d.mean():.4f} | "
          f"доля > 0.1: {(d > 0.1).mean():.1%}")
    assert agree >= 0.97
    assert d.mean() <= 0.02
    assert (d > 0.1).mean() <= 0.02


def test_matches_vps_val_check(model):
    """Та же приёмка, что deploy/check_val.py: Recall и FPR при пороге v3."""
    v = load_json("val_check.json")
    y = np.array(v["is_disorder"])
    pred = np.array([decide(model.predict(t)[0], model.threshold)["is_disorder"]
                     for t in v["texts"]])
    rec, fpr = pred[y == 1].mean(), pred[y == 0].mean()
    exp = v["expected"]
    print(f"Recall {rec:.4f} (ожид. {exp['Recall']:.4f}) | FPR {fpr:.4f} (ожид. {exp['FPR']:.4f})")
    assert abs(rec - exp["Recall"]) < 0.003
    assert abs(fpr - exp["FPR"]) < 0.003


def test_api_end_to_end(tmp_path, model):
    app = create_app(model=model, db_path=str(tmp_path / "real.sqlite"))
    with TestClient(app) as c:
        body = c.post("/predict", json={"text": RISKY}).json()
        print(body)
        assert body["class"] in set(CLASSES)
        r = c.post("/feedback", json={"id": body["id"], "verdict": "agree"})
        assert r.status_code == 200
