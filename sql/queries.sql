-- queries.sql: аналитические запросы к слоям raw / cleaned / features / enriched
-- Порядок восстановления: psql -d mh -f sql/schema.sql; psql -d mh -f sql/layers.sql

-- 1. Объём каждого слоя (ожидается 57 810 / 29 718 / 29 718 / 23 237)
SELECT 'raw.sentences' AS tbl, COUNT(*) FROM raw.sentences
UNION ALL SELECT 'cleaned.sentences', COUNT(*) FROM cleaned.sentences
UNION ALL SELECT 'features.text_stats', COUNT(*) FROM features.text_stats
UNION ALL SELECT 'enriched.model_scores', COUNT(*) FROM enriched.model_scores;

-- 2. Баланс классов по частям разбиения
SELECT split_new, status, COUNT(*) AS n,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY split_new), 1) AS pct
FROM cleaned.sentences
GROUP BY split_new, status
ORDER BY split_new, status;

-- 3. Нет утечки: общих post_id между train и test быть не должно (ожидается 0)
SELECT COUNT(DISTINCT a.post_id) AS shared_posts
FROM cleaned.sentences a
JOIN cleaned.sentences b ON a.post_id = b.post_id
WHERE a.split_new = 'train' AND b.split_new = 'test';

-- 4. EDA: средние числовых признаков по классам
SELECT status, COUNT(*) AS n,
       ROUND(AVG(n_chars)::numeric, 1)            AS mean_chars,
       ROUND(AVG(n_words)::numeric, 1)            AS mean_words,
       PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY n_words) AS median_words,
       ROUND(AVG(share_first_person)::numeric, 3) AS mean_first_person,
       ROUND(AVG(has_negation)::numeric, 3)       AS share_negation,
       SUM(is_outlier)                            AS outliers_iqr
FROM features.text_stats
GROUP BY status
ORDER BY status;

-- 5. Корреляция длины текста с признаками (ожидается ≈ 0.99, −0.26, 0.27)
SELECT ROUND(CORR(n_chars, n_words)::numeric, 2)            AS chars_words,
       ROUND(CORR(n_words, share_first_person)::numeric, 2) AS words_first_person,
       ROUND(CORR(n_words, has_negation)::numeric, 2)       AS words_negation
FROM features.text_stats;

-- 6. Средний риск по моделям и частям
SELECT part, model, COUNT(*) AS n, ROUND(AVG(risk)::numeric, 3) AS avg_risk
FROM enriched.model_scores
GROUP BY part, model
ORDER BY part, model;

-- 7. Recall и FPR на test при заданном пороге
--    (ансамбль ruBert-base, порог по OOF 0.9486 → ожидается Recall ≈ 0.843, FPR ≈ 0.067)
WITH t AS (SELECT 0.9486 AS thr),
s AS (
  SELECT (c.status <> 'Normal') AS y, (e.risk >= t.thr) AS flag
  FROM enriched.model_scores e
  JOIN cleaned.sentences c USING (data_id), t
  WHERE e.part = 'test' AND e.model = 'rubert_base'
)
SELECT ROUND(AVG(flag::int) FILTER (WHERE y)::numeric, 3)     AS recall,
       ROUND(AVG(flag::int) FILTER (WHERE NOT y)::numeric, 3) AS fpr
FROM s;

-- 8. Тексты о горе: доля флагов и класс флага (ожидается 26,7%; Depression 74%)
WITH g AS (
  SELECT *,
         CASE GREATEST(p_anxiety, p_depression, p_suicidal)
              WHEN p_depression THEN 'Depression'
              WHEN p_suicidal   THEN 'Suicidal'
              ELSE 'Anxiety' END AS flag_class
  FROM enriched.model_scores
  WHERE part = 'grief'
)
SELECT COUNT(*) AS total,
       SUM((risk >= 0.9259)::int) AS flagged,
       ROUND(100.0 * AVG((risk >= 0.9259)::int), 1) AS pct_flagged
FROM g;

SELECT flag_class, COUNT(*) AS n,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 0) AS pct_of_flags
FROM (SELECT *,
             CASE GREATEST(p_anxiety, p_depression, p_suicidal)
                  WHEN p_depression THEN 'Depression'
                  WHEN p_suicidal   THEN 'Suicidal'
                  ELSE 'Anxiety' END AS flag_class
      FROM enriched.model_scores
      WHERE part = 'grief' AND risk >= 0.9259) f
GROUP BY flag_class
ORDER BY n DESC;
