#!/usr/bin/env python3
"""
build_local_stats.py: transition statistics of the TRAINING split, overall and by lead-time bucket.

Training = cases whose first event is on 1-15 Feb 2018 (same date rule as the LSTM script).
Lead time (hours) = scheduled departure - first event of the case. Buckets are right-closed:
after_dep <=0 | tight (0,1] | normal (1,3] | early (3,6] | very_early >6.
Cases without a scheduled departure are used for the overall table only.

Checks printed: training cases/events (compare with the LSTM split) and the bucket distribution of the
TEST days' prefixes, which must equal 92 / 1,184 / 144,481 / 139,677 / 19,259 (the known test counts).

With a location column (default location_id) it also builds the table (last activity, last location) -> next
activity, and with --sample-ids it writes the last activity and last location of each frozen-sample prefix.

Usage:
  python build_local_stats.py --log log_with_dep.csv --out local_stats.json \
     --expect-train-cases 277763 --expect-train-events 1197078 --check-test-buckets
"""
import argparse, json, sys
import numpy as np, pandas as pd

C, A, T, D = "case:concept:name", "concept:name", "time:timestamp", "dep_scheduled_deptime"
BUCKETS = ["after_dep", "tight", "normal", "early", "very_early"]
TEST_BUCKET_PREFIXES = {"after_dep": 92, "tight": 1184, "normal": 144481, "early": 139677, "very_early": 19259}


def bucket_of(h):
    if h <= 0: return "after_dep"
    if h <= 1: return "tight"
    if h <= 3: return "normal"
    if h <= 6: return "early"
    return "very_early"


def case_table(log):
    """one row per case: start date info (as the LSTM script), lead hours, bucket"""
    t_naive = pd.to_datetime(log[T])                       # same parse as the LSTM script (split by date)
    start = t_naive.groupby(log[C]).transform("min")
    t_utc = pd.to_datetime(log[T], utc=True)
    d_utc = pd.to_datetime(log[D], utc=True, errors="coerce")
    first_utc = t_utc.groupby(log[C]).transform("min")
    dep = d_utc.groupby(log[C]).transform("first")
    lead = (dep - first_utc).dt.total_seconds() / 3600.0
    cs = pd.DataFrame({C: log[C], "start": start, "lead": lead}).drop_duplicates(C).set_index(C)
    cs["bucket"] = [bucket_of(h) if pd.notna(h) else None for h in cs["lead"]]
    cs["split"] = np.where((cs.start.dt.year == 2018) & (cs.start.dt.month == 2) & (cs.start.dt.day <= 15), "train",
                   np.where((cs.start.dt.year == 2018) & (cs.start.dt.month == 2) & (cs.start.dt.day >= 17) & (cs.start.dt.day <= 20), "test", "other"))
    return cs


def build(log, eos="[EOS]", loc_col="location_id", sample_ids=None):
    cs = case_table(log)
    has_loc = loc_col in log.columns
    df = log[[C, A, T] + ([loc_col] if has_loc else [])].copy()
    if has_loc: df["loc"] = df[loc_col].astype(str)        # same conversion as the LSTM script
    df["_t"] = pd.to_datetime(df[T])
    df = df.sort_values([C, "_t"], kind="stable")
    df["to"] = df.groupby(C)[A].shift(-1).fillna(eos)
    df = df.join(cs[["bucket", "split"]], on=C)
    tr = df[df["split"] == "train"]
    last = {}
    for (a, b), n in tr.groupby([A, "to"]).size().items():
        last.setdefault(a, {})[b] = int(n)
    lastb = {k: {} for k in BUCKETS}
    for (bk, a, b), n in tr.dropna(subset=["bucket"]).groupby(["bucket", A, "to"]).size().items():
        lastb[bk].setdefault(a, {})[b] = int(n)
    last_loc = None
    if has_loc:
        last_loc = {}
        for (a, l, b), n in tr.groupby([A, "loc", "to"]).size().items():
            last_loc.setdefault(a, {}).setdefault(l, {})[b] = int(n)
    sample_tab = None
    if sample_ids is not None:
        if not has_loc: sys.exit(f"[error] --sample-ids needs the column {loc_col} in the log")
        df["sample_id"] = df[C].astype(str) + "#" + (df.groupby(C).cumcount() + 1).astype(str)
        t = df.drop_duplicates("sample_id").set_index("sample_id")[[A, "loc"]].rename(columns={A: "last_activity", "loc": "last_location"})
        missing = [i for i in sample_ids if i not in t.index]
        if missing: sys.exit(f"[error] {len(missing)} sample ids not found in the log, e.g. {missing[:3]}")
        sample_tab = t.loc[list(sample_ids)].reset_index()
    te = df[df["split"] == "test"].dropna(subset=["bucket"])
    test_counts = te.groupby("bucket").size().reindex(BUCKETS).fillna(0).astype(int).to_dict()
    return last, lastb, last_loc, sample_tab, test_counts, tr[C].nunique(), len(tr), int(tr["bucket"].isna().sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--expect-train-cases", type=int, default=0)
    ap.add_argument("--expect-train-events", type=int, default=0)
    ap.add_argument("--check-test-buckets", action="store_true")
    ap.add_argument("--loc-col", default="location_id")
    ap.add_argument("--sample-ids", default=None, help="llm_sample_ids.csv; writes --sample-out")
    ap.add_argument("--sample-out", default="sample_last_location.csv")
    a = ap.parse_args()
    ids = pd.read_csv(a.sample_ids)["sample_id"].astype(str).tolist() if a.sample_ids else None
    last, lastb, last_loc, sample_tab, test_counts, nc, ne, n_nolead = build(pd.read_csv(a.log), loc_col=a.loc_col, sample_ids=ids)
    print(f"training cases: {nc:,}; training events: {ne:,}; training events without lead time: {n_nolead:,}")
    if a.expect_train_cases and nc != a.expect_train_cases: sys.exit(f"[error] expected {a.expect_train_cases:,} training cases")
    if a.expect_train_events and ne != a.expect_train_events: sys.exit(f"[error] expected {a.expect_train_events:,} training events")
    assert sum(sum(v.values()) for v in last.values()) == ne
    print("test-day prefixes per bucket:", test_counts)
    if a.check_test_buckets and test_counts != TEST_BUCKET_PREFIXES:
        sys.exit(f"[error] test bucket counts differ from the known {TEST_BUCKET_PREFIXES}; the lead-time computation does not match")
    json.dump({"meta": {"train_cases": nc, "train_events": ne, "buckets": BUCKETS,
                        "bucket_rule": "right-closed: <=0 | (0,1] | (1,3] | (3,6] | >6 hours"},
               "last": last, "last_bucket": lastb, "last_loc": last_loc}, open(a.out, "w"), indent=1, sort_keys=True)
    print(f"wrote {a.out}")
    if sample_tab is not None:
        sample_tab.to_csv(a.sample_out, index=False)
        print(f"wrote {a.sample_out} ({len(sample_tab)} rows)")


if __name__ == "__main__":
    main()
