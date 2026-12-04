"""Rebuild the LLM input folder inside Kaggle (no raw data leaves Kaggle).
Creates activities.json, fewshot_pool.jsonl (same recipe as export_llm_inputs.py: seed 42, 300 train prefixes),
and a test_predictions.csv with lead_hours added, plus llm_sample_ids.csv.
Usage: python build_llm_inputs.py --log cleaned_log.csv --real-dir lstm_real_out --out-dir llm_nap_in"""
import argparse, json, os, random, shutil, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lstm_loc_x as L

ap = argparse.ArgumentParser()
ap.add_argument("--log", required=True); ap.add_argument("--real-dir", default="lstm_real_out")
ap.add_argument("--out-dir", default="llm_nap_in"); ap.add_argument("--pool-size", type=int, default=300)
ap.add_argument("--expect", action="store_true")
a = ap.parse_args()
os.makedirs(a.out_dir, exist_ok=True)

cfg = L.Config(out_dir=a.out_dir, expected_split_sizes=(277763, 19211, 69771) if a.expect else None)
L.set_seed(cfg.seed)
df = pd.read_csv(a.log)
traces = L.load_traces(df, cfg)
train_t, val_t, test_t = L.split_traces(traces, cfg)
vocab = L.Vocab(cfg, train_t)
tvc = train_t["variant"].value_counts().to_dict()
train_s = L.build_prefixes(train_t, vocab, cfg, tvc)

allowed = [x for x in vocab.itos if x not in (cfg.pad_token, cfg.unk_token)]
json.dump({"activities": allowed, "eos_token": cfg.eos_token},
          open(os.path.join(a.out_dir, "activities.json"), "w"), ensure_ascii=False, indent=2)
rng = random.Random(cfg.seed)
pool = rng.sample(train_s, min(a.pool_size, len(train_s)))
with open(os.path.join(a.out_dir, "fewshot_pool.jsonl"), "w") as f:
    for s in pool:
        f.write(json.dumps({"prefix": [vocab.itos[i] for i in s["x"]], "next": vocab.itos[s["y"]]}, ensure_ascii=False) + chr(10))
print("activities:", len(allowed), "| pool:", len(pool))

# lead_hours at each case's FIRST event, from the same log
c, t, d = cfg.case_id_col, cfg.timestamp_col, cfg.dep_col
lg = df[[c, t, d]].copy()
lg[t] = pd.to_datetime(lg[t], utc=True); lg[d] = pd.to_datetime(lg[d], utc=True)
lg = lg.sort_values([c, t]).drop_duplicates(c, keep="first")
lead = pd.DataFrame({"case_id": lg[c].astype(str).values, "lead_hours": ((lg[d] - lg[t]).dt.total_seconds() / 3600.0).values})

tp = pd.read_csv(os.path.join(a.real_dir, "test_predictions.csv"))
tp["case_id"] = tp["case_id"].astype(str)
tp = tp.drop(columns=[x for x in ("lead_hours",) if x in tp.columns]).merge(lead, on="case_id", how="left")
if tp["lead_hours"].isna().any():
    raise SystemExit("[error] %d rows have no lead_hours" % int(tp["lead_hours"].isna().sum()))
def bucket(h):
    return "after_dep" if h <= 0 else "tight" if h <= 1 else "normal" if h <= 3 else "early" if h <= 6 else "very_early"
if "lead_bucket" in tp.columns:
    agree = float((tp["lead_hours"].map(bucket) == tp["lead_bucket"].astype(str)).mean())
    print("lead bucket agreement with the file:", round(agree, 4))
tp.to_csv(os.path.join(a.out_dir, "test_predictions.csv"), index=False)
shutil.copy(os.path.join(a.real_dir, "llm_sample_ids.csv"), os.path.join(a.out_dir, "llm_sample_ids.csv"))
print("written to", a.out_dir, "|", len(tp), "rows with lead_hours")
