import json, time
import numpy as np
from app import predict_text, D

v = json.load(open(f"{D}/val_check.json", encoding="utf-8"))
y = np.array(v["is_disorder"])
t0 = time.time()
pred = np.array([predict_text(t)["is_disorder"] for t in v["texts"]])
rec, fpr = pred[y == 1].mean(), pred[y == 0].mean()
ok = abs(rec - v["expected"]["Recall"]) < 0.003 and abs(fpr - v["expected"]["FPR"]) < 0.003
print(f"Recall {rec:.4f} (ожид. {v['expected']['Recall']:.4f}) | "
      f"FPR {fpr:.4f} (ожид. {v['expected']['FPR']:.4f}) | {time.time() - t0:.0f} с")
print("ПРИЁМКА ПРОЙДЕНА" if ok else "РАСХОЖДЕНИЕ: сервис нельзя запускать, пришлите вывод")
