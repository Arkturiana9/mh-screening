import os, sys, csv, glob, sqlite3
from datetime import datetime

DATA = "/root/data"
DB = f"{DATA}/mh.sqlite"
BK = f"{DATA}/backups"
os.makedirs(BK, exist_ok=True)

# 1. Резервная копия (безопасна при работающем сервисе)
src = sqlite3.connect(DB)
path = f"{BK}/mh_{datetime.now():%Y%m%d_%H%M}.sqlite"
dst = sqlite3.connect(path); src.backup(dst); dst.close()
for old in sorted(glob.glob(f"{BK}/mh_*.sqlite"))[:-14]:   # храним 14 последних копий
    os.remove(old)
print("Резервная копия:", path)
if "--backup-only" in sys.argv:
    sys.exit()

# 2. Все записи в CSV (открывается в Excel)
cur = src.execute("SELECT * FROM requests ORDER BY id")
with open(f"{DATA}/requests.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f, delimiter=";")
    w.writerow([c[0] for c in cur.description])
    w.writerows(cur)
print("Выгрузка:", f"{DATA}/requests.csv")

# 3. Статистика по дням (даты в UTC)
print(f"\n{'день':10} {'запросов':>8} {'риск,%':>7} {'Suicidal':>8} {'ср.риск':>8} "
      f"{'мс':>6} {'отзывы':>6} {'несогл.':>7}")
for r in src.execute("""
    SELECT substr(created_at, 1, 10), COUNT(*), 100.0 * AVG(is_disorder),
           SUM(class = 'Suicidal'), AVG(risk_score), AVG(latency_ms),
           COUNT(feedback), SUM(feedback = 'disagree')
    FROM requests GROUP BY 1 ORDER BY 1 DESC LIMIT 14"""):
    print(f"{r[0]:10} {r[1]:8d} {r[2]:7.1f} {r[3]:8d} {r[4]:8.3f} {r[5]:6.0f} {r[6]:6d} {r[7] or 0:7d}")
src.close()