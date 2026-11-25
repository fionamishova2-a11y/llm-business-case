#!/usr/bin/env python3
"""
paired_lstm_vs_llm.py: exploratory paired comparison of each LLM / lookup system against the LSTMs on the frozen sample.

For every system S and every reference R in {LSTM, second LSTM}: exact two-sided McNemar test of the paired answers,
the accuracy difference (R - S) with a case-clustered bootstrap 95% CI, for all prefixes and for subgroups
(5 lead-time buckets, rare, frequent). Holm correction over ALL tests in this file (one exploratory family).
Invalid LLM answers (strict parsing) count as wrong.

Usage:
  python paired_lstm_vs_llm.py --dir lstm_real_out --lstm2 lstm_loc_out/test_predictions.csv --lstm2-name "LSTM+lead+loc" \
     --systems gemini_dfg=llm_predictions_dfg.csv deepseek_dfg=llm_predictions_ds_dfg.csv ... --out analysis_lstm_vs_llm.csv
"""
import argparse, json, os
import numpy as np, pandas as pd
from scipy.stats import binomtest

BUCKETS = ["after_dep", "tight", "normal", "early", "very_early"]

def strict_parse(raw, valid):
    try: o = json.loads((raw or "").strip())
    except Exception: return "__INVALID__"
    p = o.get("next_activity") if isinstance(o, dict) else None
    return p if isinstance(p, str) and p in valid else "__INVALID__"

def holm(p):
    p = np.asarray(p, float); m = len(p); order = np.argsort(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--lstm2", required=True); ap.add_argument("--lstm2-name", default="LSTM+lead+loc")
ap.add_argument("--systems", nargs="+", required=True, help="name=file (file relative to --dir)")
ap.add_argument("--extra-refs", nargs="*", default=[], help="name=file: further reference systems (e.g. Markov baselines)")
ap.add_argument("--out", default="analysis_lstm_vs_llm.csv")
ap.add_argument("--n-boot", type=int, default=2000); ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()

act = json.load(open(os.path.join(a.dir, "activities.json")))
valid = set(act["activities"]) | {act["eos_token"]}
ids = pd.read_csv(os.path.join(a.dir, "llm_sample_ids.csv"))["sample_id"].astype(str)
tp = pd.read_csv(os.path.join(a.dir, "test_predictions.csv"), dtype={"sample_id": str}).set_index("sample_id").loc[ids]
t2 = pd.read_csv(a.lstm2, dtype={"sample_id": str}).set_index("sample_id").loc[ids]
y = tp["y_true_label"].astype(str).values
assert (t2["y_true_label"].astype(str).values == y).all(), "second LSTM file has different true labels"
case = tp["case_id"].values; bucket = tp["lead_bucket"].astype(str).values
rare = tp["is_rare"].astype(str).str.lower().isin(["true", "1", "1.0"]).values
refs = {"LSTM": tp["y_pred_label"].astype(str).values == y, a.lstm2_name: t2["y_pred_label"].astype(str).values == y}
def load_ok(f):
    d = pd.read_csv(os.path.join(a.dir, f), dtype={"sample_id": str}).drop_duplicates("sample_id").set_index("sample_id").loc[ids]
    return np.array([strict_parse(r, valid) for r in d["raw"].fillna("")]) == y
for item in a.extra_refs:
    name, f = item.split("=", 1); refs[name] = load_ok(f)
sysok = {}
for item in a.systems:
    name, f = item.split("=", 1)
    d = pd.read_csv(os.path.join(a.dir, f), dtype={"sample_id": str}).drop_duplicates("sample_id").set_index("sample_id").loc[ids]
    sysok[name] = np.array([strict_parse(r, valid) for r in d["raw"].fillna("")]) == y

sub = {"all": np.ones(len(y), bool)}
for b in BUCKETS: sub[b] = bucket == b
sub["rare"], sub["frequent"] = rare, ~rare
sub = {k: m for k, m in sub.items() if m.any()}

ucase, cidx = np.unique(case, return_inverse=True); C = len(ucase)
rng = np.random.default_rng(a.seed)
W = rng.multinomial(C, np.full(C, 1.0 / C), size=a.n_boot).astype(float)       # case resampling weights

rows = []
for rn, rok in refs.items():
    for sn, sok in sysok.items():
        for g, m in sub.items():
            b = int((rok & ~sok & m).sum()); c = int((~rok & sok & m).sum())
            p = 1.0 if b + c == 0 else binomtest(b, b + c, 0.5).pvalue
            diff = (rok[m].astype(float) - sok[m].astype(float))
            num = np.bincount(cidx[m], weights=diff, minlength=C); den = np.bincount(cidx[m], minlength=C).astype(float)
            bd = (W @ num) / np.maximum(W @ den, 1)
            lo, hi = np.percentile(bd, [2.5, 97.5])
            rows.append(dict(reference=rn, system=sn, subgroup=g, n=int(m.sum()), acc_ref=rok[m].mean(), acc_system=sok[m].mean(),
                             diff_ref_minus_system=diff.mean(), ci_lo=lo, ci_hi=hi, ref_only_right=b, system_only_right=c, p=p))
r = pd.DataFrame(rows); r["p_holm"] = holm(r["p"].values)
r.to_csv(os.path.join(a.dir, a.out), index=False)
print(f"{len(r)} tests, one exploratory Holm family; sample {len(y)} prefixes, {C} cases, n_boot {a.n_boot}")
pd.set_option("display.width", 200)
print(r[r.subgroup == "all"].round(4).drop(columns=["subgroup", "n"]).to_string(index=False))
print(f"\nsmallest Holm-adjusted p over all tests: {r['p_holm'].min():.3g}; tests with Holm p < 0.05: {(r['p_holm'] < 0.05).sum()} of {len(r)}")
print(f"wrote {os.path.join(a.dir, a.out)} (all subgroups)")
