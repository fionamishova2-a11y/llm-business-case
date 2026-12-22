"""Timestamp ties in the raw log. Runs inside Kaggle only; prints counts and shares, no ids.
Checks: (1) share of rows that share case and timestamp with another row, (2) in how many tied groups
the activities differ, which pairs, and in how many cases such a group occurs, (3) the cleaning counts
that depend on the order (collapse, lead-time rule)."""
import argparse
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--log", default="luggage_log.csv")
a, _ = ap.parse_known_args()
C, A, T, D = "case:concept:name", "concept:name", "time:timestamp", "dep_scheduled_deptime"
raw = pd.read_csv(a.log, usecols=[C, A, T, D], dtype={C: str})
raw["orig_pos"] = range(len(raw))
raw[T] = pd.to_datetime(raw[T], utc=True)
raw[D] = pd.to_datetime(raw[D], utc=True)
raw[A] = raw[A].str.strip()
d = raw.sort_values([C, T, "orig_pos"]).copy()
print("rows:", len(d), "| cases:", d[C].nunique())

# 1. ties
tied = d.duplicated([C, T], keep=False)
print(f"\nrows sharing case and timestamp with another row: {int(tied.sum())} ({tied.mean():.3f})")
g = d[tied].groupby([C, T])[A].agg(n="size", k="nunique")
print(f"tied groups: {len(g)} | with one activity only: {int((g.k == 1).sum())} ({(g.k == 1).mean():.3f})"
      f" | with different activities: {int((g.k > 1).sum())} ({(g.k > 1).mean():.3f})")

# 2. which pairs differ, and in how many cases
mixed = g[g.k > 1].reset_index()[[C, T]]
m = d.merge(mixed, on=[C, T])
pairs = m.groupby([C, T])[A].agg(lambda s: " / ".join(sorted(set(s))))
print("\nmost common pairs of different activities in the same second:")
print(pairs.value_counts().head(8).to_string())
ncase = pairs.reset_index()[C].nunique()
print(f"\ncases with at least one such group: {ncase} of {d[C].nunique()} ({ncase / d[C].nunique():.4f})"
      " -> upper bound for cases whose activity order depends on file order")

# 3. cleaning counts that depend on the order
first = d.groupby(C).agg(t0=(T, "min"), dep=(D, "first"))
lead_h = (first["dep"] - first["t0"]).dt.total_seconds() / 3600
print("\ncases with lead time < -100 h:", int((lead_h < -100).sum()), "(thesis: 3)")
new = d[A] != d.groupby(C)[A].shift()
print("consecutive repeats removed by collapsing:", int((~new).sum()), f"({(~new).mean():.3f})", "(thesis: 797,967)")
