"""Causality test: engineered features of an event must not change when every later event is deleted from the log.
Usage: python test_eng_causal.py --log cleaned_log.csv [--nrows 200000]"""
import argparse, numpy as np, pandas as pd
import rt_common as C
ap = argparse.ArgumentParser(); ap.add_argument("--log", required=True); ap.add_argument("--nrows", type=int, default=None); a = ap.parse_args()
raw = pd.read_csv(a.log, nrows=a.nrows); ts = pd.to_datetime(raw[C.TS])
cut = ts.quantile(0.6); sub = raw[ts <= cut]; sub.to_csv("/tmp/_trunc_log.csv", index=False)
full = C.load_traces(a.log, a.nrows, eng=True); part = C.load_traces("/tmp/_trunc_log.csv", eng=True)
F = dict(zip(full.case_id.astype(str), full.eng)); bad = 0; n = 0
for cid, e in zip(part.case_id.astype(str), part.eng):
    f = F[cid][: len(e)]; n += len(e)
    if not np.allclose(e, f, atol=1e-6): bad += 1
print(f"[causal] {len(part)} cases / {n} events compared after deleting every event later than {cut}: cases with any changed feature = {bad}")
assert bad == 0, "features look into the future"
print("[causal] OK: no feature of an event depends on later events")
