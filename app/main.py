"""FastAPI-сервис скрининга.

Модель загружается не при импорте, а при старте приложения (lifespan).
Для тестов create_app(model=...) принимает готовую модель или заглушку.
"""
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from app import db
from app.model import decide, load_model

log = logging.getLogger("mh")
INDEX_HTML = Path(__file__).parent / "static" / "index.html"
MAX_CHARS = 5000

FALLBACK_PAGE = """<!doctype html><html lang="ru"><meta charset="utf-8">
<title>Скрининг</title>
<body style="font-family:sans-serif;max-width:640px;margin:40px auto">
<h1>Сервис скрининга работает</h1>
<p>Страница app/static/index.html не найдена. API: <a href="/docs">/docs</a>, <a href="/health">/health</a>.</p>
<p>Это инструмент скрининга, а не диагноз. Экстренная помощь: 112.</p>
</body></html>"""


class PredictIn(BaseModel):
    text: str = Field(..., max_length=MAX_CHARS, description="Текст на русском, до 5000 символов")


class FeedbackIn(BaseModel):
    id: int
    verdict: Literal["agree", "disagree"]


def env_flag(name, default):
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


def create_app(model=None, db_path=None):
    db_path = db_path or os.path.join(os.getenv("MH_DATA_DIR", "/data"), "mh.sqlite")
    save_text = env_flag("SAVE_TEXT", "0")
    require_model = env_flag("MH_REQUIRE_MODEL", "1")

    @asynccontextmanager
    async def lifespan(app):
        db.init_db(db_path)
        if app.state.model is None:
            try:
                app.state.model = load_model()
                log.warning("Модель загружена: fold=%s, threshold=%s",
                            app.state.model.fold, app.state.model.threshold)
            except Exception as exc:
                if require_model:
                    raise
                log.warning("Сервис запущен без модели: %s", exc)
        yield

    app = FastAPI(title="Скрининг ментального здоровья", version="3.0", lifespan=lifespan)
    app.state.model = model
    app.state.db_path = db_path

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index():
        if INDEX_HTML.exists():
            return FileResponse(INDEX_HTML)
        return HTMLResponse(FALLBACK_PAGE)

    @app.get("/health")
    def health():
        m = app.state.model
        try:
            n_records = db.count_requests(db_path)
        except Exception:
            n_records = None
        body = {
            "status": "ok" if m is not None else "no_model",
            "model_fold": getattr(m, "fold", None),
            "threshold": getattr(m, "threshold", None),
            "n_records": n_records,
        }
        return JSONResponse(body, status_code=200 if m is not None else 503)

    @app.post("/predict")
    def predict(req: PredictIn):
        text = req.text.strip()
        if not text:
            raise HTTPException(status_code=400, detail="Пустой текст")
        m = app.state.model
        if m is None:
            raise HTTPException(status_code=503, detail="Модель не загружена")

        t0 = time.perf_counter()
        probs, n_tokens, truncated = m.predict(text)
        result = decide(probs, m.threshold)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        p = result["probabilities"]
        row = {
            "created_at": db.utc_now(),
            "text": text if save_text else None,
            "text_chars": len(text),
            "n_tokens": int(n_tokens),
            "truncated": int(bool(truncated)),
            "class": result["class"],
            "is_disorder": int(result["is_disorder"]),
            "risk_score": result["risk_score"],
            "p_anxiety": p["Anxiety"],
            "p_depression": p["Depression"],
            "p_normal": p["Normal"],
            "p_suicidal": p["Suicidal"],
            "threshold": m.threshold,
            "model_fold": m.fold,
            "latency_ms": latency_ms,
        }
        request_id = None
        try:
            request_id = db.insert_request(db_path, row)
        except Exception:
            log.exception("Не удалось записать запрос в журнал")

        return {
            "id": request_id,
            **result,
            "n_tokens": int(n_tokens),
            "truncated": bool(truncated),
            "threshold": m.threshold,
            "model_fold": m.fold,
            "latency_ms": latency_ms,
        }

    @app.post("/feedback")
    def feedback(req: FeedbackIn):
        if not db.set_feedback(db_path, req.id, req.verdict):
            raise HTTPException(status_code=404, detail="Запись не найдена")
        return {"status": "ok"}

    return app


app = create_app()
