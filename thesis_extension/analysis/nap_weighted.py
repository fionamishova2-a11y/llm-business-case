#!/usr/bin/env python3
"""
nap_weighted.py: population-weighted accuracy for the next-activity comparison (no API calls).
The frozen sample (1,000 prefixes) is stratified (is_rare x lead bucket). Here every sample prefix is weighted by
 N_stratum(full test set) / n_stratum(sample), so the result estimates the accuracy on the whole test set.
Prints: (1) sample vs population composition, (2) raw vs weighted accuracy per system with a case-clustered bootstrap CI,
(3) weighted paired differences vs the LSTM, (4) accuracy per stratum. Strict parsing as in thesis_tables.py (invalid = wrong).
Needs the cleaned log only to count the strata of the full test set (same split and is_rare rule as the LSTM runs).

Usage (Kaggle):
  python nap_weighted.py --log /kaggle/working/cleaned_log.csv --dir lstm_real_out
"""
import argparse, json, os
import numpy as np, pandas as pd
from rt_common import load_traces, split, prefix_table, EXPECT, BUCKETS

def parse(raw, valid):
    try: o = json.loads((raw or "").strip())
    except Exception: return "__INVALID__"
    p = o.get("next_activity") if isinstance(o, dict) else None
    return p if isinstance(p, str) and p in valid else "__INVALID__"

ap = argparse.ArgumentParser()
ap.add_argument("--log", required=True); ap.add_argument("--dir", default="lstm_real_out")
ap.add_argument("--models", nargs="+", default=["Gemini=llm_predictions_{c}.csv", "DeepSeek=llm_predictions_ds_{c}.csv"])
ap.add_argument("--conds", nargs="+", default=["base", "control", "inject", "descriptive", "dfg"])
ap.add_argument("--n-boot", type=int, default=2000); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--nrows", type=int, default=None); ap.add_argument("--no-expect", action="store_true")
ap.add_argument("--out", default="nap_weighted_")
a = ap.parse_args()

# ---- population strata (full test set)
tr = load_traces(a.log, a.nrows); train, val, test = split(tr, None if a.no_expect else EXPECT)
TST = prefix_table(test, train["variant"].value_counts().to_dict())
TST["stratum"] = TST["is_rare"].astype(str) + "|" + TST["lead_bucket"].astype(str)
pop = TST.groupby("stratum").size()
print(f"[pop] full test set: {len(TST):,} prefixes in {len(pop)} strata")

# ---- sample and predictions
act = json.load(open(os.path.join(a.dir, "activities.json"))); valid = set(act["activities"]) | {act["eos_token"]}
ids = pd.read_csv(os.path.join(a.dir, "llm_sample_ids.csv"), dtype=str)["sample_id"]
tp = pd.read_csv(os.path.join(a.dir, "test_predictions.csv"), dtype={"sample_id": str}).set_index("sample_id").loc[ids]
y = tp["y_true_label"].astype(str).values
case = tp["case_id"].astype(str).values
chk = TST.set_index("sample_id").loc[ids]
mism = int((chk["is_rare"].astype(str).values != tp["is_rare"].astype(str).str.capitalize().values).sum()) + int((chk["lead_bucket"].astype(str).values != tp["lead_bucket"].astype(str).values).sum())
print(f"[check] sample strata differing from the full-test recomputation: {mism} (expected 0)")
strat = (chk["is_rare"].astype(str) + "|" + chk["lead_bucket"].astype(str)).values

sysp = {"LSTM": tp["y_pred_label"].astype(str).values}
for m in a.models:
    name, pat = m.split("=", 1)
    for c in a.conds:
        f = os.path.join(a.dir, pat.format(c=c))
        if not os.path.exists(f): print(f"[skip] {f}"); continue
        d = pd.read_csv(f, dtype={"sample_id": str}).drop_duplicates("sample_id").set_index("sample_id").loc[ids]
        sysp[f"{name}/{c}"] = np.array([parse(r, valid) for r in d["raw"].fillna("")])
ok = {k: (v == y).astype(float) for k, v in sysp.items()}

# ---- (1) composition
ns = pd.Series(strat).value_counts()
C = pd.DataFrame({"population_prefixes": pop, "population_share": pop / pop.sum(), "sample_n": ns}).fillna(0)
C["sample_share"] = C["sample_n"] / len(ids); C["weight_per_item"] = np.where(C["sample_n"] > 0, C["population_prefixes"] / C["sample_n"].replace(0, np.nan), np.nan)
C = C.sort_values("population_share", ascending=False); C.to_csv(a.out + "composition.csv")
print("\n== 1. composition: population (full test) vs frozen sample =="); print(C.round(4).to_string())
if (C["sample_n"] == 0).any(): print("[warn] strata with population but no sample items are not represented in the weighted estimate")

# ---- weighted estimate = sum_s share_s * mean_s ; case-clustered bootstrap within strata
S = [s for s in C.index if C.loc[s, "sample_n"] > 0]; share = (C.loc[S, "population_prefixes"] / C.loc[S, "population_prefixes"].sum()).values
def strat_cases(vals):
    out = []
    for s in S:
        m = strat == s; cs, inv = np.unique(case[m], return_inverse=True)
        out.append((np.bincount(inv, weights=vals[m], minlength=len(cs)), np.bincount(inv, minlength=len(cs)).astype(float)))
    return out
agg = {k: strat_cases(v) for k, v in ok.items()}
def wmean(k, W=None):
    tot = 0.0
    for sh, (sm, ct), w in zip(share, agg[k], W if W is not None else [None] * len(S)):
        tot += sh * ((sm * w).sum() / (ct * w).sum() if w is not None else sm.sum() / ct.sum())
    return tot
rng = np.random.default_rng(a.seed)
boots = [[rng.multinomial(len(ct), np.full(len(ct), 1 / len(ct))).astype(float) for (_, ct) in agg["LSTM"]] for _ in range(a.n_boot)]
names = list(ok); B = {k: np.array([wmean(k, W) for W in boots]) for k in names}
rows = []
for k in names:
    w = wmean(k); lo, hi = np.percentile(B[k], [2.5, 97.5]); r = ok[k].mean()
    d = B[k] - B["LSTM"]; dw = w - wmean("LSTM")
    rows.append(dict(system=k, raw_sample_acc=r, weighted_acc=w, w_lo=lo, w_hi=hi, diff_vs_lstm=dw, d_lo=np.percentile(d, 2.5), d_hi=np.percentile(d, 97.5)))
R = pd.DataFrame(rows); R.to_csv(a.out + "accuracy.csv", index=False)
print("\n== 2. raw sample accuracy vs population-weighted accuracy (95% case-clustered bootstrap) =="); print(R.round(3).to_string(index=False))
print("   diff_vs_lstm: weighted accuracy of the system minus the weighted accuracy of the LSTM, with its bootstrap CI")

# ---- (4) per stratum
P = pd.DataFrame({k: pd.Series(ok[k]).groupby(strat).mean() for k in names}); P.insert(0, "n", pd.Series(strat).value_counts())
P.to_csv(a.out + "per_stratum.csv"); print("\n== 3. accuracy per stratum (sample) =="); print(P.round(3).to_string())
print("\n[done] wrote", a.out + "*.csv")
