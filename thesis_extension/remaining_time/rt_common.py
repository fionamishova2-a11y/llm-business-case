"""Shared helpers for the remaining-time experiment (same log, split and ids as the next-activity study)."""
import numpy as np, pandas as pd

CASE, ACT, TS, DEP, LOC = "case:concept:name", "concept:name", "time:timestamp", "dep_scheduled_deptime", "location_id"
EXPECT = (277763, 19211, 69771)
CASE_FEATS = ["dep_airline", "dep_airport", "dep_flightnumb", "dep_flightsuff", "dep_gate_nbr", "dap_schen_ind", "dap_geog_area"]  # categorical case features of the BAC log
BUCKETS = ["after_dep", "tight", "normal", "early", "very_early"]


def lead_bucket(h):
    """right-closed rule of the thesis code: <=0 after_dep, (0,1] tight, (1,3] normal, (3,6] early, >6 very_early"""
    h = np.asarray(h, dtype=float)
    return np.select([h <= 0, h <= 1, h <= 3, h <= 6], BUCKETS[:4], default="very_early")


def _epoch_seconds(ser):
    """seconds since 1970 (UTC) for a datetime Series, tz-aware or naive (naive treated as UTC)"""
    ser = ser.dt.tz_convert("UTC").dt.tz_localize(None) if ser.dt.tz is not None else ser
    return (ser - pd.Timestamp("1970-01-01")).dt.total_seconds().values


ENG_NAMES = ["time_to_departure", "load_10min", "load_60min", "hour_sin", "hour_cos", "weekday_sin", "weekday_cos"]


def load_traces(log_path, nrows=None, case_cols=(), eng=False):
    """vectorised: one pass over the sorted log, slicing numpy arrays per case (the per-case pandas version took >15 minutes)"""
    df = pd.read_csv(log_path, usecols=[CASE, ACT, TS, DEP, LOC] + list(case_cols), nrows=nrows)
    df[TS] = pd.to_datetime(df[TS])
    df = df.sort_values([CASE, TS]).reset_index(drop=True)
    secs = _epoch_seconds(df[TS]); dep = _epoch_seconds(pd.to_datetime(df[DEP], utc=True))
    case = df[CASE].values; acts = df[ACT].astype(str).values; locs = df[LOC].astype(str).values
    first = np.flatnonzero(np.r_[True, case[1:] != case[:-1]]); last = np.r_[first[1:], len(df)]
    first_all, last_all = first, last
    if eng:      # engineered, strictly causal per-event features (see test_eng_causal.py)
        G = np.sort(secs)                                           # every event of the log: the live system as observed
        load = lambda w: (np.searchsorted(G, secs, "left") - np.searchsorted(G, secs - w, "left")).astype(float)   # events in [t-w, t)
        cnt = last_all - first_all
        start_ev = np.repeat(secs[first_all], cnt); lead_ev = np.repeat((dep[first_all] - secs[first_all]) / 3600.0, cnt)
        ttd = np.clip(lead_ev - (secs - start_ev) / 3600.0, -24, 48) / 24.0
        hod = (secs % 86400) / 3600.0; dow = ((secs // 86400) + 3) % 7     # 1970-01-01 was a Thursday
        E = np.column_stack([ttd, np.log1p(load(600)) / 8, np.log1p(load(3600)) / 10, np.sin(2 * np.pi * hod / 24), np.cos(2 * np.pi * hod / 24),
                             np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)]).astype(np.float32)
    keep = (last - first) >= 2
    first, last = first[keep], last[keep]
    start = df[TS].iloc[first].reset_index(drop=True)
    recs = dict(case_id=case[first], acts=[acts[f:l].tolist() for f, l in zip(first, last)],
                locs=[locs[f:l].tolist() for f, l in zip(first, last)], secs=[secs[f:l] for f, l in zip(first, last)],
                start=start, lead_h=(dep[first] - secs[first]) / 3600.0)
    if eng:
        recs["eng"] = [E[f:l] for f, l in zip(first, last)]
    for c in case_cols:
        recs[c] = df[c].astype(str).values[first]
    tr = pd.DataFrame(recs); tr["variant"] = tr["acts"].map(tuple)
    return tr


def split(tr, expect=EXPECT):
    tr = tr.sort_values("start").reset_index(drop=True)
    y, m, d = tr["start"].dt.year, tr["start"].dt.month, tr["start"].dt.day
    feb = (y == 2018) & (m == 2)
    parts = (tr[feb & (d <= 15)].reset_index(drop=True), tr[feb & (d == 16)].reset_index(drop=True),
             tr[feb & (d >= 17) & (d <= 20)].reset_index(drop=True))
    got = tuple(len(p) for p in parts)
    if expect is not None and got != tuple(expect):
        raise SystemExit(f"split sizes {got} differ from expected {tuple(expect)}")
    print(f"[split] train/val/test cases = {got}")
    return parts


def prefix_table(tr, variant_counts=None, rare_thr=5):
    """one row per prefix k = 1..n (n = number of events); target = minutes from event k to the last event of the case"""
    ci, kk, rem, el, la, ll, lead, cid, rare = [], [], [], [], [], [], [], [], []
    for i, r in enumerate(tr.itertuples(index=False)):
        t = r.secs; n = len(t)
        ci.append(np.full(n, i)); kk.append(np.arange(1, n + 1))
        rem.append((t[-1] - t) / 60.0); el.append((t - t[0]) / 60.0)
        la.append(np.array(r.acts, dtype=object)); ll.append(np.array(r.locs, dtype=object))
        lead.append(np.full(n, r.lead_h)); cid.append(np.full(n, str(r.case_id), dtype=object))
        if variant_counts is not None:
            rare.append(np.full(n, variant_counts.get(r.variant, 0) <= rare_thr))
    T = pd.DataFrame(dict(ci=np.concatenate(ci), k=np.concatenate(kk), remaining_min=np.concatenate(rem), elapsed_min=np.concatenate(el),
                          last_act=np.concatenate(la), last_loc=np.concatenate(ll), lead_h=np.concatenate(lead), case_id=np.concatenate(cid)))
    if variant_counts is not None:
        T["is_rare"] = np.concatenate(rare)
    T["sample_id"] = T["case_id"] + "#" + T["k"].astype(str)
    T["lead_bucket"] = lead_bucket(T["lead_h"].values)
    return T


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = np.abs(y - p)
    return dict(mae=e.mean(), medae=np.median(e), log_mae=np.abs(np.log1p(y) - np.log1p(np.clip(p, 0, None))).mean())
