## Слои данных PostgreSQL

Папка `sql/` содержит слои, собранные в Colab: raw, cleaned, features, enriched.

```bash
createdb mh
psql -d mh -f sql/schema.sql
psql -d mh -f sql/layers.sql      # если файл .gz: gunzip -k sql/layers.sql.gz
psql -d mh -f sql/queries.sql