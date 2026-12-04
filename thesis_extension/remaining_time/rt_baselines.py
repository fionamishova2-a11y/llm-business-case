#!/usr/bin/env python3
"""Remaining-time baselines + the files the LLM runs and the analysis need.  No API calls.
Writes to --out-dir: rt_sample.csv, rt_stats.json, rt_demos.json, rt_pred_<baseline>.csv (frozen sample), rt_full_<baseline>.csv, rt_baselines_summary.csv
Usage (Kaggle):  python rt_baselines.py --log /kaggle/working/cleaned_log.csv --real-dir lstm_real_out --out-dir rt_out"""
import argparse, json, os
import numpy as np, pandas as pd
from rt_common import *

ap = argparse.ArgumentParser()
ap.add_argument("--log", required=True); ap.add_argument("--real-dir", default="lstm_real_out"); ap.add_argument("--out-dir", default="rt_out")
ap.add_argument("--min-n", type=int, default=20); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--nrows", type=int, default=None)
ap.add_argument("--no-expect", action="store_true", help="skip the split-size check (synthetic data only)")
a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)

tr = load_traces(a.log, a.nrows)
train, val, test = split(tr, None if a.no_expect else EXPECT)
vc = train["variant"].value_counts().to_dict()
TRN, TST = prefix_table(train, vc), prefix_table(test, vc)
print(f"[info] prefixes train={len(TRN)} test={len(TST)}")

# ---------- frozen sample (same ids as the next-activity study) ----------
ids = pd.read_csv(os.path.join(a.real_dir, "llm_sample_ids.csv"), dtype=str)["sample_id"]
meta = pd.read_csv(os.path.join(a.real_dir, "test_predictions.csv"), dtype={"sample_id": str}).set_index("sample_id").loc[ids]
S = TST.set_index("sample_id").loc[ids].reset_index()
assert len(S) == len(ids) and (S["case_id"].values == meta["case_id"].astype(str).values).all()
assert (S["k"].values == meta["prefix_len"].values).all(), "prefix length mismatch between the log and the stored sample"
S["is_rare"] = meta["is_rare"].values; S["lead_bucket"] = meta["lead_bucket"].values; S["prefix"] = [" | ".join(test.iloc[int(c)].acts[:int(k)]) for c, k in zip(S["ci"], S["k"])]
print(f"[check] prefix text differs from the stored sample prefix in {(S['prefix'].values != meta['prefix'].values).sum()} of {len(S)} rows (expected 0 on the real log)")
eos = (meta["y_true_label"].values == "[EOS]")
print(f"[check] sample prefixes with [EOS] as next activity: {eos.sum()}; with remaining time 0: {(S.remaining_min == 0).sum()}")
assert ((S.remaining_min.values[eos]) == 0).all(), "EOS target but remaining time > 0"
steps = {}
for r in S.itertuples(index=False):
    c = test.iloc[int(r.ci)]; steps[r.sample_id] = [float((x - c.secs[0]) / 60) for x in c.secs[:int(r.k)]]
json.dump(steps, open(os.path.join(a.out_dir, "rt_steps.json"), "w"))
S[["sample_id", "case_id", "k", "is_rare", "lead_bucket", "lead_h", "last_act", "last_loc", "elapsed_min", "remaining_min", "prefix"]].to_csv(os.path.join(a.out_dir, "rt_sample.csv"), index=False)

# ---------- statistics from the training split ----------
g = TRN.groupby("last_act")["remaining_min"]
stats = {"global_median": float(TRN.remaining_min.median()), "global_mean": float(TRN.remaining_min.mean()),
         "by_last": {k: dict(n=int(len(v)), median=float(v.median()), q25=float(v.quantile(.25)), q75=float(v.quantile(.75))) for k, v in g}}
json.dump(stats, open(os.path.join(a.out_dir, "rt_stats.json"), "w"), indent=1)

# ---------- demonstrations: 8 training prefixes, one per octile of remaining time ----------
rng = np.random.default_rng(a.seed)
order = TRN["remaining_min"].rank(method="first").values; octile = np.floor((order - 1) / len(TRN) * 8).astype(int)
demos = []
for o in range(8):
    i = int(rng.choice(np.where(octile == o)[0])); r = TRN.iloc[i]; c = train.iloc[int(r.ci)]; k = int(r.k)
    demos.append(dict(case_id=str(r.case_id), k=k, acts=c.acts[:k], elapsed_min=[float((x - c.secs[0]) / 60) for x in c.secs[:k]], remaining_min=float(r.remaining_min)))
json.dump(demos, open(os.path.join(a.out_dir, "rt_demos.json"), "w"), indent=1)

# ---------- baselines (medians minimise the absolute error) ----------
gm = stats["global_median"]
def table(keys):
    t = TRN.groupby(keys)["remaining_min"].agg(["median", "size"]); return t[t["size"] >= a.min_n]["median"]
t_last = TRN.groupby("last_act")["remaining_min"].median()
t_loc, t_lead = table(["last_act", "last_loc"]), table(["last_act", "lead_bucket"])

def predict(D, name):
    last = D["last_act"].map(t_last).fillna(gm).values
    if name == "global_median": return np.full(len(D), gm)
    if name == "last_median": return last
    key = ["last_act", "last_loc"] if name == "last_loc_median" else ["last_act", "lead_bucket"]
    t = t_loc if name == "last_loc_median" else t_lead
    m = pd.MultiIndex.from_frame(D[key]); v = t.reindex(m).values
    return np.where(np.isnan(v), last, v)

rows = []
for name in ["global_median", "last_median", "last_loc_median", "last_lead_median"]:
    for tag, D in [("full", TST), ("sample", S)]:
        p = predict(D, name); mm = metrics(D.remaining_min.values, p)
        rows.append(dict(system=name, data=tag, n=len(D), **mm))
        out = pd.DataFrame(dict(sample_id=D["sample_id"].values, y_true_min=D["remaining_min"].values, y_pred_min=p))
        out.to_csv(os.path.join(a.out_dir, f"rt_{'pred' if tag == 'sample' else 'full'}_{name}.csv"), index=False)
R = pd.DataFrame(rows); R.to_csv(os.path.join(a.out_dir, "rt_baselines_summary.csv"), index=False)
print(R.round(3).to_string(index=False))
print("\ndistribution of remaining minutes (test): ", TST.remaining_min.describe(percentiles=[.25, .5, .75, .9]).round(1).to_dict())
