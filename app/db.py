"""Журнал запросов в SQLite (WAL). Ошибка записи не должна ломать ответ сервиса."""
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  text TEXT,
  text_chars INTEGER, n_tokens INTEGER, truncated INTEGER,
  class TEXT, is_disorder INTEGER, risk_score REAL,
  p_anxiety REAL, p_depression REAL, p_normal REAL, p_suicidal REAL,
  threshold REAL, model_fold INTEGER, latency_ms REAL,
  feedback TEXT, feedback_at TEXT
)
"""


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _connect(path):
    return closing(sqlite3.connect(path, timeout=5))


def init_db(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with _connect(path) as con:
        con.execute("PRAGMA journal_mode=WAL")
        con.execute(SCHEMA)
        con.commit()


def insert_request(path, row):
    cols = ", ".join(f'"{c}"' for c in row)
    marks = ", ".join("?" for _ in row)
    with _connect(path) as con:
        cur = con.execute(f"INSERT INTO requests ({cols}) VALUES ({marks})", list(row.values()))
        con.commit()
        return cur.lastrowid


def set_feedback(path, request_id, verdict):
    with _connect(path) as con:
        cur = con.execute(
            "UPDATE requests SET feedback = ?, feedback_at = ? WHERE id = ?",
            (verdict, utc_now(), request_id),
        )
        con.commit()
        return cur.rowcount > 0


def count_requests(path):
    with _connect(path) as con:
        return con.execute("SELECT COUNT(*) FROM requests").fetchone()[0]
