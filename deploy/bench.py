import sys, os, time, json, resource
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

D = os.path.dirname(os.path.abspath(__file__))
name = sys.argv[1]
mb = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
m_import = mb()

meta = json.load(open(f"{D}/meta.json", encoding="utf-8"))
bench = json.load(open(f"{D}/bench.json", encoding="utf-8"))
texts = bench["texts"]
ref_risk, ref_cls = np.array(bench["ref_risk"]), np.array(bench["ref_class"])
NORMAL = meta["normal_index"]

tok = Tokenizer.from_file(f"{D}/tokenizer/tokenizer.json")
tok.enable_truncation(meta["max_length"])
tok.enable_padding(pad_id=tok.token_to_id("[PAD]"), pad_token="[PAD]")

so = ort.SessionOptions()
so.intra_op_num_threads = 1
so.inter_op_num_threads = 1
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
t0 = time.perf_counter()
sess = ort.InferenceSession(f"{D}/{name}", so, providers=["CPUExecutionProvider"])
load_s, m_load = time.perf_counter() - t0, mb()

def run(batch):
    enc = tok.encode_batch(batch)
    feed = {"input_ids":      np.array([e.ids for e in enc], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
            "token_type_ids": np.array([e.type_ids for e in enc], dtype=np.int64)}
    z = sess.run(None, {k: feed[k] for k in meta["inputs"]})[0]
    z = z - z.max(1, keepdims=True); e = np.exp(z)
    return e / e.sum(1, keepdims=True)

p = np.vstack([run(texts[b:b + 16]) for b in range(0, len(texts), 16)])
d = np.abs((1 - p[:, NORMAL]) - ref_risk)
agree = (p.argmax(1) == ref_cls).mean()
ok = agree >= 0.97 and d.mean() <= 0.02 and (d > 0.1).mean() <= 0.02

for s in texts[:10]:
    run([s])
t = []
for s in texts[:300]:
    t1 = time.perf_counter(); run([s]); t.append((time.perf_counter() - t1) * 1000)
p50, p95, p99 = np.percentile(t, [50, 95, 99])

print(f"=== {name} ===")
print(f"память: после импорта {m_import:.0f} МБ | после загрузки модели {m_load:.0f} МБ | пик {mb():.0f} МБ")
print(f"загрузка модели {load_s:.1f} с")
print(f"совпадение классов {agree:.1%} | ср. расхождение {d.mean():.4f} | "
      f"доля > 0.1: {(d > 0.1).mean():.1%} | точность {'OK' if ok else 'НЕ OK'}")
print(f"время: медиана {p50:.0f} мс | p95 {p95:.0f} мс | p99 {p99:.0f} мс")
