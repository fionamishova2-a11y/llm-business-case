#!/usr/bin/env python3
"""
build_dfg_text.py: write the directly-follows graph (DFG) of the TRAINING split as plain text,
for use as prompt content (the "DFG" condition).

Training split = cases whose first event is on 1-15 Feb 2018, exactly as in the LSTM script
(pd.to_datetime without utc, first-event date). Nothing from validation or test is used.

One line per transition, grouped by source activity (alphabetical), most frequent first:
    Source -> Target ( frequency = 123 mean_time_min = 4.5 )
A case end is written as the target "[EOS]" (it is one of the classes to predict).
"mean_time_min" is the mean time between the two events, in minutes ([EOS] lines have none).

Usage:
  python build_dfg_text.py --log cleaned_log.csv --out dfg_global.txt \
      --expect-train-cases 277763 --expect-train-events 1197078 [--min-freq 1]
"""
import argparse, sys
import numpy as np, pandas as pd

C, A, T = "case:concept:name", "concept:name", "time:timestamp"


def build(log: pd.DataFrame, min_freq: int = 1, eos: str = "[EOS]"):
    log = log[[C, A, T]].copy()
    log[T] = pd.to_datetime(log[T])
    first = log.groupby(C)[T].transform("min")
    train = log[(first.dt.year == 2018) & (first.dt.month == 2) & (first.dt.day <= 15)]
    n_cases, n_events = train[C].nunique(), len(train)
    df = train.sort_values([C, T], kind="stable").reset_index(drop=True)
    nxt_act = df.groupby(C)[A].shift(-1)
    nxt_ts = df.groupby(C)[T].shift(-1)
    df["to"] = nxt_act.fillna(eos)
    df["dt_min"] = (nxt_ts - df[T]).dt.total_seconds() / 60.0     # NaN for the last event
    g = df.groupby([A, "to"]).agg(freq=("to", "size"), mean_min=("dt_min", "mean")).reset_index()
    g = g[g["freq"] >= min_freq]
    g = g.sort_values([A, "freq", "to"], ascending=[True, False, True])
    lines = []
    for r in g.itertuples(index=False):
        src, dst, f, m = r
        if dst == eos or pd.isna(m):
            lines.append(f"{src} -> {dst} ( frequency = {f} )")
        else:
            lines.append(f"{src} -> {dst} ( frequency = {f} mean_time_min = {m:.1f} )")
    return lines, n_cases, n_events


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--min-freq", type=int, default=1)
    ap.add_argument("--expect-train-cases", type=int, default=0)
    ap.add_argument("--expect-train-events", type=int, default=0)
    a = ap.parse_args()
    lines, nc, ne = build(pd.read_csv(a.log), a.min_freq)
    print(f"training cases: {nc:,}; training events: {ne:,}")
    if a.expect_train_cases and nc != a.expect_train_cases:
        sys.exit(f"[error] expected {a.expect_train_cases:,} training cases, got {nc:,}")
    if a.expect_train_events and ne != a.expect_train_events:
        sys.exit(f"[error] expected {a.expect_train_events:,} training events, got {ne:,}")
    text = "\n".join(lines) + "\n"
    open(a.out, "w").write(text)
    print(f"wrote {a.out}: {len(lines)} transitions, {len(text):,} characters (about {len(text)//4:,} tokens)")


if __name__ == "__main__":
    main()
