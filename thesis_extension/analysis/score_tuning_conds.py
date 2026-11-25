#!/usr/bin/env python3
"""
score_tuning_conds.py: compare prompt conditions on the TUNING set (500 instances, 16 Feb).
Strict parsing (invalid = wrong), accuracy overall / rare / frequent, exact McNemar vs a reference condition.
Usage: python score_tuning_conds.py --dir tuning_out --tags ref_control ref_dfg loc_last loc_lastloc --ref ref_control
Reads llm_predictions_<tag>.csv (sample_id, raw) and test_predictions.csv (sample_id, y_true_label, is_rare).
"""
import argparse, json, os
import pandas as pd
from scipy.stats import binomtest

def strict(raw, valid):
    try: o = json.loads((raw or "").strip())
    except Exception: return "__INVALID__"
    p = o.get("next_activity") if isinstance(o, dict) else None
    return p if isinstance(p, str) and p in valid else "__INVALID__"

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True); ap.add_argument("--tags", nargs="+", required=True); ap.add_argument("--ref", default=None)
a = ap.parse_args()
_act = json.load(open(os.path.join(a.dir, "activities.json")))
valid = (set(_act["activities"]) | {_act["eos_token"]}) if isinstance(_act, dict) else set(_act)
ids = pd.read_csv(os.path.join(a.dir, "llm_sample_ids.csv"))["sample_id"].astype(str)
gt = pd.read_csv(os.path.join(a.dir, "test_predictions.csv"), dtype={"sample_id": str}).set_index("sample_id").loc[ids]
rare = gt["is_rare"].astype(str).str.lower().isin(["true", "1", "1.0"]).values
ok, rows = {}, []
for t in a.tags:
    p = pd.read_csv(os.path.join(a.dir, f"llm_predictions_{t}.csv"), dtype={"sample_id": str}).drop_duplicates("sample_id").set_index("sample_id").loc[ids]
    pred = p["raw"].fillna("").map(lambda r: strict(r, valid))
    ok[t] = (pred.values == gt["y_true_label"].values)
    assert len(pred) == len(ids)
    rows.append(dict(tag=t, n=len(ids), acc=ok[t].mean(), rare=ok[t][rare].mean(),
                     frequent=ok[t][~rare].mean(), invalid=int((pred == "__INVALID__").sum())))
r = pd.DataFrame(rows)
if a.ref:
    for t in a.tags:
        if t == a.ref: continue
        b = int((ok[t] & ~ok[a.ref]).sum()); c = int((~ok[t] & ok[a.ref]).sum())
        r.loc[r.tag == t, ["diff_vs_ref", "b_only_this", "c_only_ref", "p_mcnemar"]] = [ok[t].mean() - ok[a.ref].mean(), b, c, binomtest(b, b + c, .5).pvalue if b + c else 1.0]
print(r.round(4).to_string(index=False))
