# Скрининг признаков психических расстройств по русскоязычному тексту

![CI](https://github.com/Arkturiana9/mh-screening/actions/workflows/ci.yml/badge.svg)

Итоговый учебный проект (вариант Г, здравоохранение). Сервис получает текст на русском языке
и оценивает риск признаков тревожности, депрессии или суицидальных мыслей
(4 класса: Anxiety, Depression, Normal, Suicidal; risk = 1 - P(Normal), порог 0.9259).

**Это инструмент скрининга и поддержки решений специалиста, а не средство постановки диагноза.**

Модель: ruBert-base (fold 2), экспорт в ONNX fp32. На test: Recall 0.877, FPR 0.090.
Задержка на VPS 1 vCPU: медиана 67 мс, p95 141 мс.

## Структура

    app/            FastAPI-сервис (main.py), модель и правило решения (model.py), журнал SQLite (db.py)
    app/static/     веб-страница сервиса
    tests/          pytest: unit, интеграционные с заглушкой модели, тесты на реальной модели
    deploy/         как сервис развёрнут на VPS (systemd), скрипты bench.py и check_val.py
    notebooks/      ноутбуки Colab: данные, обучение, оценка
    models/         сюда кладётся модель (в git не хранится)
    sql/            содержит слои, собранные в Colab: raw, cleaned, features, enriched
    data/           содержит исходные данные 
    Dockerfile, docker-compose.yml, .github/workflows/ci.yml

## Модель

Файл model.onnx (около 680 МБ) не хранится в git. Ссылка на архив: см. models/README.md.
Распакуйте deploy_v3.zip в папку models/.

## Тесты

    pip install -r requirements-dev.txt
    pytest --cov=app --cov-report=term-missing          # с заглушкой модели, как в CI
    MH_MODEL_DIR=models pytest tests/test_real_model.py -v   # на настоящей модели

Тесты на настоящей модели в CI пропускаются (skipped), так как модели в репозитории нет.

## Docker

    docker compose up --build
    # http://localhost:8000, документация API: http://localhost:8000/docs

Модель подключается в контейнер как том ./models:/models, в образ не копируется.

## CI (GitHub Actions)

При каждом push в main: тесты и покрытие (порог 60 %, таблица в Summary запуска),
проверка docker-compose.yml, сборка Docker-образа и smoke-тест контейнера (/health, /, /docs).

## Развёртывание на VPS

Сервис на VPS (1 vCPU, 2 ГБ RAM, без SSH-доступа) работает через systemd и venv
(файлы в deploy/). Docker на сервере не используется: модель занимает около 1 ГБ памяти,
и накладные расходы Docker на 2 ГБ рискованны. Переносимость подтверждается Docker-образом,
который собирается и проверяется в CI.

## API

- GET /health: статус, номер фолда, порог, число записей в журнале
- POST /predict с телом {"text": "..."}: класс, risk_score, is_disorder, вероятности, n_tokens, truncated, id
- POST /feedback с телом {"id": 1, "verdict": "agree"} или "disagree"
