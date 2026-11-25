#!/usr/bin/env python3
"""
make_lookup_predictions.py: non-LLM baselines from the training-split statistics, written in the same format as the LLM
prediction files so analyze_llm_v2.py can score them next to the LLM conditions.

  lookup_last : most frequent next activity after the last activity (all bags)
  lookup_loc  : most frequent next activity after (last activity, last location);
                falls back to lookup_last when fewer than --min-n training events (same rule as the prompt)

Usage:
  python make_lookup_predictions.py --stats local_stats.json --locations lstm_real_out/sample_last_location.csv --out-dir lstm_real_out
Writes <out-dir>/llm_predictions_lookup_last.csv and llm_predictions_lookup_loc.csv (sample_id, raw, llm_pred_label).
"""
import argparse, json, os
import pandas as pd

def top(c):
    return sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]

ap = argparse.ArgumentParser()
ap.add_argument("--stats", required=True); ap.add_argument("--locations", required=True)
ap.add_argument("--out-dir", required=True); ap.add_argument("--min-n", type=int, default=20)
a = ap.parse_args()
st = json.load(open(a.stats))
sl = pd.read_csv(a.locations, dtype=str)
res = {"lookup_last": [], "lookup_loc": []}; n_fallback = 0
for act, loc in zip(sl["last_activity"], sl["last_location"]):
    base = top(st["last"][act])
    res["lookup_last"].append(base)
    c = (st["last_loc"].get(act, {}) or {}).get(loc)
    if c and sum(c.values()) >= a.min_n: res["lookup_loc"].append(top(c))
    else: res["lookup_loc"].append(base); n_fallback += 1
for name, preds in res.items():
    pd.DataFrame({"sample_id": sl["sample_id"], "run": 0,
                  "raw": [json.dumps({"next_activity": p}) for p in preds], "llm_pred_label": preds}
                 ).to_csv(os.path.join(a.out_dir, f"llm_predictions_{name}.csv"), index=False)
print(f"wrote lookup_last and lookup_loc for {len(sl)} ids to {a.out_dir}; lookup_loc used the fallback for {n_fallback}")
