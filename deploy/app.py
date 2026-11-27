import os, json, time, sqlite3, logging
from datetime import datetime, timezone
from typing import Literal
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from tokenizers import Tokenizer

D = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("MH_DATA_DIR", "/root/data")
DB_PATH = f"{DATA_DIR}/mh.sqlite"
SAVE_TEXT = True          # False: в базу пишутся только результаты, без самого текста
log = logging.getLogger("uvicorn.error")

# ---------- Модель (как в проверенной версии) ----------
meta = json.load(open(f"{D}/meta.json", encoding="utf-8"))
th = json.load(open(f"{D}/threshold_v3.json", encoding="utf-8"))
assert th["fold"] == meta["fold"], "Порог подобран для другой модели"
T, CLASSES, NORMAL = th["threshold"], meta["classes"], meta["normal_index"]
MAXLEN = meta["max_length"]

tok = Tokenizer.from_file(f"{D}/tokenizer/tokenizer.json")
tok.enable_truncation(MAXLEN)

so = ort.SessionOptions()
so.intra_op_num_threads = 1
so.inter_op_num_threads = 1
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
sess = ort.InferenceSession(f"{D}/model.onnx", so, providers=["CPUExecutionProvider"])

def predict_text(text: str) -> dict:
    e = tok.encode(text)
    feed = {"input_ids":      np.array([e.ids], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask], dtype=np.int64),
            "token_type_ids": np.array([e.type_ids], dtype=np.int64)}
    z = sess.run(None, {k: feed[k] for k in meta["inputs"]})[0][0]
    p = np.exp(z - z.max()); p /= p.sum()
    risk = float(1 - p[NORMAL])
    is_disorder = risk >= T
    if is_disorder:
        q = p.copy(); q[NORMAL] = -1
        cls = CLASSES[int(q.argmax())]
    else:
        cls = "Normal"
    return {"class": cls, "is_disorder": bool(is_disorder), "risk_score": round(risk, 4),
            "probabilities": {c: round(float(x), 4) for c, x in zip(CLASSES, p)},
            "n_tokens": len(e.ids), "truncated": len(e.ids) >= MAXLEN}

# ---------- База данных SQLite ----------
P_COLS = ["p_" + c.lower() for c in CLASSES]   # p_anxiety, p_depression, p_normal, p_suicidal

def db_exec(sql, params=()):
    con = sqlite3.connect(DB_PATH, timeout=10)
    try:
        with con:
            return con.execute(sql, params)
    finally:
        con.close()

def db_one(sql, params=()):
    con = sqlite3.connect(DB_PATH, timeout=10)
    try:
        return con.execute(sql, params).fetchone()
    finally:
        con.close()

def now_utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def init_db():
    os.makedirs(DATA_DIR, exist_ok=True)
    db_exec("PRAGMA journal_mode=WAL")
    db_exec(f"""CREATE TABLE IF NOT EXISTS requests (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT NOT NULL,
        text TEXT,
        text_chars INTEGER,
        n_tokens INTEGER,
        truncated INTEGER,
        class TEXT,
        is_disorder INTEGER,
        risk_score REAL,
        {", ".join(c + " REAL" for c in P_COLS)},
        threshold REAL,
        model_fold INTEGER,
        latency_ms REAL,
        feedback TEXT,
        feedback_at TEXT)""")
    db_exec("CREATE INDEX IF NOT EXISTS idx_requests_created ON requests(created_at)")

def save_request(text, res, ms):
    p = res["probabilities"]
    cols = ["created_at", "text", "text_chars", "n_tokens", "truncated", "class", "is_disorder",
            "risk_score", *P_COLS, "threshold", "model_fold", "latency_ms"]
    vals = [now_utc(), text if SAVE_TEXT else None, len(text), res["n_tokens"], int(res["truncated"]),
            res["class"], int(res["is_disorder"]), res["risk_score"], *[p[c] for c in CLASSES],
            T, meta["fold"], round(ms, 1)]
    sql = f"INSERT INTO requests ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})"
    return db_exec(sql, vals).lastrowid

init_db()

# ---------- Веб-сервис ----------
app = FastAPI(title="Mental health text screening")

class Req(BaseModel):
    text: str

class Feedback(BaseModel):
    id: int
    verdict: Literal["agree", "disagree"]

@app.get("/", include_in_schema=False)
def index():
    return FileResponse(f"{D}/index.html")

@app.post("/predict")
def predict(r: Req):
    text = r.text.strip()[:5000]
    if not text:
        raise HTTPException(400, "Пустой текст")
    t0 = time.perf_counter()
    res = predict_text(text)
    ms = (time.perf_counter() - t0) * 1000
    try:
        res["id"] = save_request(text, res, ms)
    except Exception:
        log.exception("Не удалось записать запрос в базу")   # ответ всё равно отдаём
        res["id"] = None
    return res

@app.post("/feedback")
def feedback(f: Feedback):
    cur = db_exec("UPDATE requests SET feedback = ?, feedback_at = ? WHERE id = ?",
                  (f.verdict, now_utc(), f.id))
    if cur.rowcount == 0:
        raise HTTPException(404, "Запись не найдена")
    return {"status": "ok"}

@app.get("/health")
def health():
    try:
        rows = db_one("SELECT COUNT(*) FROM requests")[0]
    except Exception:
        rows = None
    return {"status": "ok", "fold": meta["fold"], "threshold": T, "db_rows": rows}