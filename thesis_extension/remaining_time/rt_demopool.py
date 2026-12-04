#!/usr/bin/env python3
"""Pool of training-split prefixes for demonstration selection (no API calls; inside Kaggle only).
Writes <out-dir>/rt_demo_pool.json: random train prefixes with activities, elapsed minutes, lead time, remaining time.
Usage: python rt_demopool.py --log /kaggle/working/cleaned_log.csv --out-dir rt_out --n 30000"""
import argparse, json, os
import numpy as np
from rt_common import *

ap = argparse.ArgumentParser()
ap.add_argument("--log", required=True); ap.add_argument("--out-dir", default="rt_out")
ap.add_argument("--n", type=int, default=30000); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--nrows", type=int, default=None); ap.add_argument("--no-expect", action="store_true")
a = ap.parse_args()
tr = load_traces(a.log, a.nrows)
train, val, test = split(tr, None if a.no_expect else EXPECT)
TRN = prefix_table(train, train["variant"].value_counts().to_dict())
rng = np.random.default_rng(a.seed)
idx = rng.choice(len(TRN), size=min(a.n, len(TRN)), replace=False)
pool = []
for i in idx:
    r = TRN.iloc[int(i)]; c = train.iloc[int(r.ci)]; k = int(r.k)
    pool.append(dict(case_id=str(r.case_id), k=k, acts=c.acts[:k], elapsed_min=[round(float((x - c.secs[0]) / 60), 2) for x in c.secs[:k]],
                     remaining_min=float(r.remaining_min), lead_h=float(r.lead_h), lead_bucket=str(lead_bucket(r.lead_h)), last_act=c.acts[k - 1]))
json.dump(pool, open(os.path.join(a.out_dir, "rt_demo_pool.json"), "w"))
import collections
print(f"[done] {len(pool)} pool prefixes (train only) ->", os.path.join(a.out_dir, "rt_demo_pool.json"))
print("[info] per lead bucket:", dict(collections.Counter(p["lead_bucket"] for p in pool)))
