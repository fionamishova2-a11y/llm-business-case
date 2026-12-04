#!/usr/bin/env python3
"""
Reference preprocessing pipeline for the BRU baggage-handling event log
(next-activity prediction).

Implements the three confirmed decisions:
  (1) collapse-all consecutive duplicates (keep first timestamp)
  (2) remove rare classes below the t=500 natural break  -> 9 classes
  (3) remove the 3 extreme negative-lead-time cases (>100h after departure)

Run locally in ~/Desktop/lstm_code. Every step prints its counts so you can
check them against the Chapter 5.2 draft.
"""

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
CFG = dict(
    raw_log        = "luggage_log_1.csv",
    cleaned_out    = "lstm_out/cleaned_log.csv",
    pairs_out      = "lstm_out/prefix_target_pairs.csv",

    case_col       = "case:concept:name",
    act_col        = "concept:name",
    ts_col         = "time:timestamp",

    # % VERIFY: exact column name of the scheduled departure attribute in the
    # raw log. The script tries to auto-detect it; set explicitly if needed.
    sched_dep_col  = None,

    rare_threshold = 500,     # rare := #cases(activity) < 500  -> 9 classes
    neg_lead_cutoff_h = -100, # remove cases with lead_h < -100 (first event >100h after departure)
    min_trace_len  = 2,       # after collapsing
    eos_token      = "[EOS]",

    # % VERIFY: is_rare (trace-variant) threshold for RQ2 stratification.
    rare_variant_freq = 0.001,
)


def find_sched_dep_col(df, cfg):
    if cfg["sched_dep_col"] and cfg["sched_dep_col"] in df.columns:
        return cfg["sched_dep_col"]
    cands = [c for c in df.columns
             if any(k in c.lower() for k in ("depart", "sched", "sobt", "std"))]
    if not cands:
        raise KeyError(
            "Could not auto-detect the scheduled-departure column. "
            f"Columns available: {list(df.columns)}. "
            "Set CFG['sched_dep_col'] explicitly.")
    print(f"[init] using scheduled-departure column: {cands[0]!r} "
          f"(candidates: {cands})")
    return cands[0]


def main(cfg=CFG):
    c, a, ts = cfg["case_col"], cfg["act_col"], cfg["ts_col"]

    # --- load ---------------------------------------------------------------
    df = pd.read_csv(cfg["raw_log"])
    df[ts] = pd.to_datetime(df[ts], utc=True, errors="coerce")
    sched = find_sched_dep_col(df, cfg)
    df[sched] = pd.to_datetime(df[sched], utc=True, errors="coerce")
    print(f"[raw] events={len(df):,}  cases={df[c].nunique():,}  "
          f"activities={df[a].nunique()}")

    # --- step 1: deterministic ordering ------------------------------------
    # capture original row position BEFORE any sort, so ties are reproducible
    df["_orig"] = np.arange(len(df))
    df = df.sort_values([c, ts, "_orig"]).reset_index(drop=True)

    # --- step 2: per-case lead time ----------------------------------------
    # lead_h = scheduled departure - first observed event  (hours)
    first_evt = df.groupby(c)[ts].transform("min")
    dep       = df.groupby(c)[sched].transform("first")
    df["lead_h"] = (dep - first_evt).dt.total_seconds() / 3600.0
    n_nan = df.groupby(c)["lead_h"].first().isna().sum()
    print(f"[lead] cases with missing scheduled departure (lead_h=NaN): {n_nan:,} "
          f"-> kept for RQ1, excluded from lead buckets")

    # --- step 3: remove extreme negative lead times ------------------------
    # first event >100h AFTER departure  <=>  lead_h < -100
    bad = df.groupby(c)["lead_h"].first()
    bad_cases = bad[bad < cfg["neg_lead_cutoff_h"]].index
    df = df[~df[c].isin(bad_cases)].reset_index(drop=True)
    print(f"[neg-lead] cases removed (lead_h < {cfg['neg_lead_cutoff_h']}): "
          f"{len(bad_cases)}")   # expect 3

    # --- step 4: collapse consecutive duplicates (keep first timestamp) -----
    same_case = df[c].eq(df[c].shift())
    same_act  = df[a].eq(df[a].shift())
    keep = ~(same_case & same_act)
    removed = (~keep).sum()
    df = df[keep].reset_index(drop=True)
    print(f"[collapse] consecutive-duplicate events removed: {removed:,}")  # expect 797,967

    # --- step 5: drop short traces (<2 events after collapsing) -------------
    sizes = df.groupby(c)[a].transform("size")
    short = df.groupby(c)[a].size()
    short_cases = short[short < cfg["min_trace_len"]].index
    df = df[sizes >= cfg["min_trace_len"]].reset_index(drop=True)
    print(f"[short] traces <{cfg['min_trace_len']} events removed: "
          f"{len(short_cases):,}")   # expect 10,418
    print(f"[short] after: events={len(df):,}  cases={df[c].nunique():,}")

    # --- step 6: remove rare classes (case-level) --------------------------
    cases_per_act = df.groupby(a)[c].nunique().sort_values()
    rare_acts = cases_per_act[cases_per_act < cfg["rare_threshold"]].index
    cases_with_rare = df.loc[df[a].isin(rare_acts), c].unique()
    ev_before = len(df)
    df = df[~df[c].isin(cases_with_rare)].reset_index(drop=True)
    print(f"[rare] rare classes removed ({len(rare_acts)}): {list(rare_acts)}")
    print(f"[rare] cases removed: {len(cases_with_rare):,}  "
          f"events removed: {ev_before - len(df):,}")   # expect 662 / 4,277
    print(f"[rare] vocabulary: -> {df[a].nunique()} real activities "
          f"(+1 EOS = {df[a].nunique()+1} prediction classes)")
    assert len(rare_acts) == 9, f"expected 9 rare classes, got {len(rare_acts)}"

    # --- attributes for RQ2 stratification (derived, not filtered) ---------
    cases = df.groupby(c).agg(lead_h=("lead_h", "first"))
    bins   = [-np.inf, 0, 1, 3, 6, np.inf]
    labels = ["after_dep", "tight_0-1h", "normal_1-3h", "early_3-6h", "very_early_6h+"]
    cases["lead_bucket"] = pd.cut(cases["lead_h"], bins=bins, labels=labels)
    variant = df.groupby(c)[a].apply(tuple)
    vfreq = variant.value_counts(normalize=True)
    cases["is_rare"] = variant.map(vfreq) < cfg["rare_variant_freq"]
    df = df.merge(cases[["lead_bucket", "is_rare"]], left_on=c, right_index=True)

    df.drop(columns=["_orig"]).to_csv(cfg["cleaned_out"], index=False)
    print(f"[save] cleaned log -> {cfg['cleaned_out']}  "
          f"events={len(df):,}  cases={df[c].nunique():,}")

    # --- step 7: append EOS + generate prefix-target pairs (k >= 1) ---------
    rows = []
    for cid, g in df.sort_values([c, ts, "_orig"] if "_orig" in df else [c, ts]).groupby(c):
        seq = g[a].tolist() + [cfg["eos_token"]]      # n real acts + EOS
        for k in range(1, len(seq)):                  # prefix length k >= 1
            rows.append((cid, k, "|".join(seq[:k]), seq[k]))
    pairs = pd.DataFrame(rows, columns=["case", "prefix_len", "prefix", "target"])
    pairs.to_csv(cfg["pairs_out"], index=False)
    print(f"[pairs] prefix-target pairs: {len(pairs):,} "
          f"(min prefix length = 1, target space includes EOS)")


if __name__ == "__main__":
    main()
