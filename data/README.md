# Данные

Источник: [psytechlab/presuisidal_antisuisidal_dataset-master](https://huggingface.co/datasets/psytechlab/presuisidal_antisuisidal_dataset-master)
(Буянов, Соченков и др., Труды ИСП РАН, 2025), лицензия MIT. Ручная разметка, русский язык.

| Папка | Файл | Описание |
|---|---|---|
| raw/ | train/val/test.parquet | Исходный датасет без изменений: 57 810 предложений, 45 меток |
| processed/ | mental_health_ru_clean_v2.csv | Маппинг v2 в 4 класса (Anxiety, Depression, Normal, Suicidal), Other удалён; разбиение StratifiedGroupKFold по post_id, seed 42 (split_new: train 22 206 / val 2 522 / test 4 990); 29 718 строк |
| processed/ | grief_only_texts.csv | 701 текст с меткой «смерть близких», отдельный проверочный набор без метки класса |
| samples/ | test_sample.csv | По 20 предложений каждого класса из test (seed 42) |
| samples/ | grief_sample.csv | 20 текстов о горе |
| samples/ | predict_requests.json | Примеры тел запросов к POST /predict с ожидаемым классом |

Скачать исходные данные заново:

    from datasets import load_dataset
    load_dataset("psytechlab/presuisidal_antisuisidal_dataset-master")

Те же данные в виде слоёв PostgreSQL лежат в sql/. Журнал запросов сервиса (SQLite) в репозиторий не входит: в нём тексты пользователей.
