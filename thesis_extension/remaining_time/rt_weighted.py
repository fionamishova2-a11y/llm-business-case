#!/usr/bin/env python3
"""Population-weighted remaining-time MAE for the frozen sample (inside Kaggle only; reads the log only to count test-set strata).
Weight of a sample prefix = (test prefixes in its is_rare x lead_bucket stratum) / (sample prefixes in that stratum).
Usage: python rt_weighted.py --log cleaned_log.csv --out-dir rt_out --ref "LSTM" --systems "LSTM=rt_pred_lstm_all_eng.csv" "DS lead k=32=rt_pred_lead_k32.csv" ...
Also checks the weighting: weighted sample MAE of every system that has a full-test file (rt_full_<name>.csv) is printed next to its true MAE."""
import argparse, json, os
import numpy as np, pandas as pd
from rt_common import *

ap = argparse.ArgumentParser()
ap.add_argument("--log", required=True); ap.add_argument("--out-dir", default="rt_out")
ap.add_argument("--systems", nargs="+", required=True); ap.add_argument("--ref", required=True)
ap.add_argument("--n-boot", type=int, default=1000); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--nrows", type=int, default=None); ap.add_argument("--no-expect", action="store_true")
a = ap.parse_args()
pf = os.path.join(a.out_dir, "rt_pop_strata.json")
if os.path.exists(pf) and a.nrows is None: pop = json.load(open(pf))
else:
    tr = load_traces(a.log, a.nrows); train, val, test = split(tr, None if a.no_expect else EXPECT)
    TST = prefix_table(test, train["variant"].value_counts().to_dict())
    pop = (TST["is_rare"].astype(str) + "|" + TST["lead_bucket"].astype(str)).value_counts().to_dict()
    print(f"[info] test prefixes {sum(pop.values())} (expected 304693)")
    if a.nrows is None: json.dump(pop, open(pf, "w"))
S = pd.read_csv(os.path.join(a.out_dir, "rt_sample.csv"), dtype={"sample_id": str, "case_id": str})
st = (S["is_rare"].astype(str) + "|" + S["lead_bucket"]).values
ns = pd.Series(st).value_counts().to_dict()
w = np.array([pop[s] / ns[s] for s in st]); y = S["remaining_min"].values
print(f"[weights] sample {len(S)} -> population {w.sum():.0f}; strata: " + ", ".join(f"{s}:{pop[s]}/{ns[s]}" for s in sorted(ns)))
P = {}
for it in a.systems:
    name, f = it.rsplit("=", 1)
    d = pd.read_csv(os.path.join(a.out_dir, f), dtype={"sample_id": str}).drop_duplicates("sample_id").set_index("sample_id").loc[S["sample_id"]]
    col = "y_pred_min" if "y_pred_min" in d else "pred_min"; P[name] = np.clip(d[col].values.astype(float), 0, None)
names = list(P); assert a.ref in P
E = {n: np.abs(y - P[n]) for n in names}
# stratified case-clustered bootstrap (cases resampled within strata), weights kept as population weights
rng = np.random.default_rng(a.seed); B = np.zeros((a.n_boot, len(S)))
for s_, idx in pd.Series(st).groupby(st).indices.items():
    cases, inv = np.unique(S["case_id"].values[idx], return_inverse=True); m = len(cases)
    for b in range(a.n_boot): B[b, idx] = np.bincount(rng.integers(0, m, m), minlength=m)[inv]
Bw = B * w
wm = lambda v: (Bw @ v) / Bw.sum(1)
rows = []
for n in names:
    bs = wm(E[n]); full = os.path.join(a.out_dir, "rt_full_" + n + ".csv")
    rows.append(dict(system=n, raw_mae=E[n].mean(), weighted_mae=(w * E[n]).sum() / w.sum(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                     weighted_medae=float(np.sort(E[n])[np.searchsorted(np.cumsum(w[np.argsort(E[n])]) / w.sum(), 0.5)])))
print("\n== population-weighted MAE (minutes), 95% stratified case-clustered bootstrap ==")
print(pd.DataFrame(rows).round(2).to_string(index=False))
rows = []
for n in names:
    if n == a.ref: continue
    d = E[n] - E[a.ref]; bs = wm(d)
    rows.append(dict(system=n, ref=a.ref, diff_weighted=(w * d).sum() / w.sum(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
print(f"\n== weighted paired MAE difference, system minus {a.ref} (>0: system worse) ==")
print(pd.DataFrame(rows).round(2).to_string(index=False))
