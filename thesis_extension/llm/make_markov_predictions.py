#!/usr/bin/env python3
"""
make_markov_predictions.py: Markov and majority baselines on the frozen LLM sample, from the TRAINING split only.

  majority  : always the most frequent next activity in the training data
  markov1   : most frequent next activity after the last activity (equals lookup_last)
  markov2/3 : same with the last 2 / 3 activities, backing off to shorter contexts when the context is unseen
Training = cases whose first event is on 1-15 February (same date rule as the LSTM script).
Prefix of sample id '{case}#{k}' = the first k events of the case; the log's next activity must equal the stored true label.

Usage:
  python make_markov_predictions.py --log cleaned_log.csv --sample-dir lstm_real_out --out-dir lstm_real_out \
      --expect-train-cases 277763
Writes <out-dir>/llm_predictions_{majority,markov1,markov2,markov3}.csv (sample_id, raw, llm_pred_label).
"""
import argparse, json, os, sys
from collections import Counter, defaultdict
import pandas as pd

C, A, T, EOS = "case:concept:name", "concept:name", "time:timestamp", "[EOS]"

def top(cnt):
    return sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]

ap = argparse.ArgumentParser()
ap.add_argument("--log", required=True); ap.add_argument("--sample-dir", required=True); ap.add_argument("--out-dir", required=True)
ap.add_argument("--expect-train-cases", type=int, default=0); ap.add_argument("--max-order", type=int, default=3)
a = ap.parse_args()

log = pd.read_csv(a.log, usecols=[C, A, T])
log["_t"] = pd.to_datetime(log[T])
log = log.sort_values([C, "_t"], kind="stable")
seqs = log.groupby(C, sort=False)[A].apply(list)
start = log.groupby(C, sort=False)["_t"].min()
is_train = ((start.dt.year == 2018) & (start.dt.month == 2) & (start.dt.day <= 15)).reindex(seqs.index).values
if a.expect_train_cases and int(is_train.sum()) != a.expect_train_cases:
    sys.exit(f"[error] {int(is_train.sum()):,} training cases, expected {a.expect_train_cases:,}")
print(f"training cases: {int(is_train.sum()):,}")

N = a.max_order
counts = [None] + [defaultdict(Counter) for _ in range(N)]
glob_cnt = Counter()
for seq, tr in zip(seqs.values, is_train):
    if not tr: continue
    nxt = seq[1:] + [EOS]
    for i in range(len(seq)):                       # prefix = seq[:i+1], next = nxt[i]
        glob_cnt[nxt[i]] += 1
        for n in range(1, N + 1):
            if i + 1 >= n: counts[n][tuple(seq[i + 1 - n:i + 1])][nxt[i]] += 1
best = [None] + [{k: top(v) for k, v in counts[n].items()} for n in range(1, N + 1)]
majority = top(glob_cnt)
print(f"majority next activity in training: {majority}")

ids = pd.read_csv(os.path.join(a.sample_dir, "llm_sample_ids.csv"))["sample_id"].astype(str).tolist()
tp = pd.read_csv(os.path.join(a.sample_dir, "test_predictions.csv"), dtype={"sample_id": str}).set_index("sample_id").loc[ids]
y = tp["y_true_label"].astype(str).values
seq_of = dict(zip(seqs.index.astype(str), seqs.values))
out = {"majority": [], **{f"markov{n}": [] for n in range(1, N + 1)}}
for sid, ytrue in zip(ids, y):
    case, k = sid.rsplit("#", 1); k = int(k); seq = seq_of[case]
    nxt = seq[k] if k < len(seq) else EOS
    if nxt != ytrue: sys.exit(f"[error] {sid}: log says next={nxt!r} but the stored true label is {ytrue!r}")
    out["majority"].append(majority)
    for n in range(1, N + 1):
        p = None
        for m in range(min(n, k), 0, -1):            # back off to shorter contexts
            p = best[m].get(tuple(seq[k - m:k]))
            if p is not None: break
        out[f"markov{n}"].append(p if p is not None else majority)
for name, preds in out.items():
    pd.DataFrame({"sample_id": ids, "run": 0, "raw": [json.dumps({"next_activity": p}) for p in preds], "llm_pred_label": preds}
                 ).to_csv(os.path.join(a.out_dir, f"llm_predictions_{name}.csv"), index=False)
    acc = sum(p == t for p, t in zip(preds, y)) / len(y)
    print(f"{name:9s} accuracy on the {len(y)} sample prefixes: {acc:.3f}")
