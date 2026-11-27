"""Unit-тесты логики модели. Настоящая модель не нужна."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from app.model import CLASSES, OnnxModel, decide, load_model, read_config, softmax


def test_softmax_is_distribution():
    p = softmax([0.1, 3.0, -2.0, 0.2])
    assert p.shape == (4,)
    assert p.sum() == pytest.approx(1.0)
    assert int(p.argmax()) == 1


def test_softmax_is_stable_for_big_logits():
    p = softmax([1000.0, 0.0, 0.0, 0.0])
    assert np.isfinite(p).all()
    assert p[0] == pytest.approx(1.0)


def test_decide_disorder_takes_argmax_without_normal():
    r = decide([0.30, 0.10, 0.05, 0.55], threshold=0.9259)
    assert r["class"] == "Suicidal"
    assert r["is_disorder"] is True
    assert r["risk_score"] == pytest.approx(0.95)


def test_decide_never_returns_normal_when_risk_above_threshold():
    r = decide([0.1, 0.2, 0.6, 0.1], threshold=0.3)
    assert r["class"] == "Depression"
    assert r["is_disorder"] is True


def test_decide_below_threshold_is_normal():
    r = decide([0.05, 0.05, 0.85, 0.05], threshold=0.9259)
    assert r["class"] == "Normal"
    assert r["is_disorder"] is False


def test_decide_threshold_is_inclusive():
    assert decide([0.25, 0.25, 0.5, 0.0], threshold=0.5)["is_disorder"] is True


def test_probabilities_follow_class_order():
    r = decide([0.1, 0.2, 0.3, 0.4], threshold=0.9)
    assert list(r["probabilities"]) == CLASSES


def write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def test_read_config_defaults(tmp_path, monkeypatch):
    monkeypatch.delenv("MH_THRESHOLD", raising=False)
    assert read_config(tmp_path) == {"threshold": 0.9259, "fold": None, "max_len": 128}


def test_read_config_from_json(tmp_path, monkeypatch):
    monkeypatch.delenv("MH_THRESHOLD", raising=False)
    write_json(tmp_path / "meta.json", {"fold": 2, "max_len": 256, "threshold": 0.5})
    write_json(tmp_path / "threshold_v3.json", {"threshold": 0.9, "fold": 2})
    assert read_config(tmp_path) == {"threshold": 0.9, "fold": 2, "max_len": 256}


def test_read_config_fold_mismatch(tmp_path):
    write_json(tmp_path / "meta.json", {"fold": 2})
    write_json(tmp_path / "threshold_v3.json", {"threshold": 0.9, "fold": 3})
    with pytest.raises(RuntimeError):
        read_config(tmp_path)


def test_threshold_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv("MH_THRESHOLD", "0.8")
    assert read_config(tmp_path)["threshold"] == 0.8


def test_load_model_without_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(str(tmp_path))


def stub_model(output, input_names=("input_ids", "attention_mask"), overflowing=()):
    """OnnxModel без загрузки файлов: токенизатор и ONNX-сессия — заглушки."""
    m = OnnxModel.__new__(OnnxModel)
    enc = SimpleNamespace(ids=[2, 15, 16, 3], attention_mask=[1, 1, 1, 1],
                          type_ids=[0, 0, 0, 0], overflowing=list(overflowing))
    m.tokenizer = SimpleNamespace(encode=lambda text: enc)
    m.input_names = list(input_names)
    m.feeds_seen = []

    def run(_outputs, feeds):
        m.feeds_seen.append(feeds)
        return [np.array([output], dtype=np.float32)]

    m.sess = SimpleNamespace(run=run)
    return m


def test_onnx_wrapper_applies_softmax_to_logits():
    m = stub_model([0.1, 3.0, -2.0, 0.2])
    probs, n_tokens, truncated = m.predict("текст")
    feeds = m.feeds_seen[0]
    assert set(feeds) == {"input_ids", "attention_mask"}
    assert feeds["input_ids"].dtype == np.int64
    assert feeds["input_ids"].shape == (1, 4)
    assert n_tokens == 4 and truncated is False
    assert probs.sum() == pytest.approx(1.0)
    assert int(probs.argmax()) == 1


def test_onnx_wrapper_keeps_probabilities():
    m = stub_model([0.1, 0.2, 0.3, 0.4], input_names=("input_ids", "attention_mask", "token_type_ids"))
    probs, _, _ = m.predict("текст")
    assert "token_type_ids" in m.feeds_seen[0]
    assert probs == pytest.approx([0.1, 0.2, 0.3, 0.4], abs=1e-6)


def test_onnx_wrapper_reports_truncation():
    m = stub_model([0.0, 0.0, 0.0, 0.0], overflowing=[object()])
    _, _, truncated = m.predict("очень длинный текст")
    assert truncated is True
