"""Модель и правило решения.

Модуль не загружает модель при импорте: это делает load_model(),
которую сервис вызывает при старте. Поэтому тесты подменяют модель
заглушкой, и файл model.onnx (680 МБ) в GitHub Actions не нужен.
"""
import json
import os
from pathlib import Path

import numpy as np

CLASSES = ["Anxiety", "Depression", "Normal", "Suicidal"]
NORMAL_IDX = CLASSES.index("Normal")
DEFAULT_THRESHOLD = 0.9259
DEFAULT_MAX_LEN = 128


def softmax(logits):
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def decide(probs, threshold):
    """risk = 1 - P(Normal). Если risk >= T, класс = argmax среди трёх классов
    расстройств, иначе Normal."""
    probs = np.asarray(probs, dtype=np.float64)
    risk = float(1.0 - probs[NORMAL_IDX])
    is_disorder = risk >= threshold
    if is_disorder:
        masked = probs.copy()
        masked[NORMAL_IDX] = -np.inf
        label = CLASSES[int(np.argmax(masked))]
    else:
        label = "Normal"
    return {
        "class": label,
        "is_disorder": bool(is_disorder),
        "risk_score": round(risk, 6),
        "probabilities": {c: round(float(p), 6) for c, p in zip(CLASSES, probs)},
    }


def find_file(model_dir, pattern):
    folder = Path(model_dir)
    hits = sorted(folder.rglob(pattern)) if folder.is_dir() else []
    if not hits:
        raise FileNotFoundError(f"В папке {model_dir} не найден файл {pattern}")
    return hits[0]


def read_config(model_dir):
    """Порог, номер фолда и длина входа из meta.json и threshold_v3.json.
    threshold_v3.json читается вторым и имеет приоритет (правило v3)."""
    cfg = {"threshold": DEFAULT_THRESHOLD, "fold": None, "max_len": DEFAULT_MAX_LEN}
    folds = {}
    for name in ("meta.json", "threshold_v3.json"):
        try:
            path = find_file(model_dir, name)
        except FileNotFoundError:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for key in ("threshold", "T", "thr"):
            if isinstance(data.get(key), (int, float)):
                cfg["threshold"] = float(data[key])
        for key in ("fold", "model_fold"):
            if isinstance(data.get(key), int):
                folds[name] = data[key]
        for key in ("max_len", "max_length"):
            if isinstance(data.get(key), int):
                cfg["max_len"] = data[key]
    if len(set(folds.values())) > 1:
        raise RuntimeError(f"Фолд модели и порога не совпадают: {folds}")
    if folds:
        cfg["fold"] = next(iter(folds.values()))
    if os.getenv("MH_THRESHOLD"):
        cfg["threshold"] = float(os.environ["MH_THRESHOLD"])
    return cfg


class OnnxModel:
    """ruBert-base (fold 2) в ONNX Runtime fp32, один поток."""

    def __init__(self, model_dir):
        self.cfg = read_config(model_dir)
        self.threshold = self.cfg["threshold"]
        self.fold = self.cfg["fold"]
        tok_path = find_file(model_dir, "tokenizer.json")
        onnx_path = find_file(model_dir, os.getenv("MH_ONNX_FILE", "*.onnx"))

        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(tok_path))
        self.tokenizer.enable_truncation(max_length=self.cfg["max_len"])
        self.tokenizer.no_padding()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.getenv("OMP_NUM_THREADS", "1"))
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
        self.input_names = [i.name for i in self.sess.get_inputs()]

    def encode(self, text):
        enc = self.tokenizer.encode(text)
        all_feeds = {
            "input_ids": np.array([enc.ids], dtype=np.int64),
            "attention_mask": np.array([enc.attention_mask], dtype=np.int64),
            "token_type_ids": np.array([enc.type_ids], dtype=np.int64),
        }
        feeds = {name: all_feeds[name] for name in self.input_names if name in all_feeds}
        return feeds, len(enc.ids), len(enc.overflowing) > 0

    def predict(self, text):
        """Возвращает (вероятности 4 классов, число токенов, был ли текст обрезан)."""
        feeds, n_tokens, truncated = self.encode(text)
        out = np.asarray(self.sess.run(None, feeds)[0][0], dtype=np.float64)
        if np.all(out >= 0) and abs(out.sum() - 1.0) < 1e-3:
            probs = out  # модель уже отдаёт вероятности
        else:
            probs = softmax(out)  # модель отдаёт логиты
        return probs, n_tokens, truncated


def load_model(model_dir=None):
    model_dir = model_dir or os.getenv("MH_MODEL_DIR", "/models")
    return OnnxModel(model_dir)
