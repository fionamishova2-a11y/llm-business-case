#!/usr/bin/env python3
"""Remaining-time analysis on the frozen sample (n=1000).  No API calls.
Per system: MAE, median AE, log-scale MAE (minutes), invalid answers (imputed with the training median), case-clustered stratified
bootstrap CIs for MAE; by subgroup; paired differences vs a reference with bootstrap CI + exact-sign-free Wilcoxon signed-rank p, Holm.
Usage:  python rt_analyze.py --out-dir rt_out --systems "global=rt_pred_global_median.csv" "LSTM=rt_pred_lstm.csv" "Gemini/base=rt_pred_gemini_base.csv" ...
        --ref last_loc"""
import argparse, json, os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", default="rt_out"); ap.add_argument("--systems", nargs="+", required=True, help="name=file (file in --out-dir)")
ap.add_argument("--ref", default=None, help="reference system name for the paired tests (default: first system)")
ap.add_argument("--n-boot", type=int, default=2000); ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()

S = pd.read_csv(os.path.join(a.out_dir, "rt_sample.csv"), dtype={"sample_id": str, "case_id": str})
y = S["remaining_min"].values; gm = json.load(open(os.path.join(a.out_dir, "rt_stats.json")))["global_median"]
P, INV = {}, {}
for item in a.systems:
    name, f = item.split("=", 1); d = pd.read_csv(os.path.join(a.out_dir, f), dtype={"sample_id": str}).drop_duplicates("sample_id").set_index("sample_id").loc[S["sample_id"]]
    col = "y_pred_min" if "y_pred_min" in d else "pred_min"; p = d[col].values.astype(float)
    INV[name] = int(np.isnan(p).sum()); P[name] = np.where(np.isnan(p), gm, np.clip(p, 0, None))
names = list(P); ref = a.ref or names[0]; assert ref in P
E = np.column_stack([np.abs(y - P[n]) for n in names]); LE = np.column_stack([np.abs(np.log1p(y) - np.log1p(P[n])) for n in names])

# ---- stratified, case-clustered bootstrap weights (cases resampled within the 10 rare x lead-bucket strata) ----
rng = np.random.default_rng(a.seed); strata = S["is_rare"].astype(str) + "|" + S["lead_bucket"]
W = np.zeros((a.n_boot, len(S)))
for s_, idx in S.groupby(strata).indices.items():
    cases, inv = np.unique(S["case_id"].values[idx], return_inverse=True); m = len(cases)
    for b in range(a.n_boot):
        W[b, idx] = np.bincount(rng.integers(0, m, m), minlength=m)[inv]

def boot_mean(v):          # v: per-row values (n,) or (n, S)
    return (W @ v) / W.sum(1, keepdims=True) if v.ndim == 2 else (W @ v) / W.sum(1)
def ci(x): return np.percentile(x, [2.5, 97.5], axis=0)

subs = {"all": np.ones(len(S), bool), "rare": S["is_rare"].values.astype(bool), "frequent": ~S["is_rare"].values.astype(bool),
        "ends_now (remaining=0)": y == 0, "continues (remaining>0)": y > 0}
for b in ["after_dep", "tight", "normal", "early", "very_early"]: subs[b] = (S["lead_bucket"] == b).values

rows = []
for sg, m in subs.items():
    for j, n in enumerate(names):
        w = W[:, m]; est = E[m, j].mean(); bs = (w @ E[m, j]) / w.sum(1); lo, hi = ci(bs)
        rows.append(dict(subgroup=sg, n=int(m.sum()), system=n, mae=est, mae_lo=lo, mae_hi=hi, medae=np.median(E[m, j]), log_mae=LE[m, j].mean(), **{f"within_{t}s": (E[m, j] <= t / 60.0).mean() for t in (60, 120, 300, 600)}, invalid=INV[n] if sg == "all" else None))
R = pd.DataFrame(rows); R.to_csv(os.path.join(a.out_dir, "rt_results_by_subgroup.csv"), index=False)
print("== MAE (minutes) on the frozen sample, 95% case-clustered bootstrap CI ==")
print(R[R.subgroup == "all"].drop(columns="subgroup").round(2).to_string(index=False))
print("\n(within_Ns = share of predictions whose absolute error is at most N seconds; thresholds from the thesis, Section 4.6.4)")
piv = R.pivot(index="subgroup", columns="system", values="mae")[names].loc[list(subs)]; print("\n== MAE by subgroup =="); print(piv.round(1).to_string())

# ---- paired differences against the reference (positive = system has lower MAE than ref) ----
jr = names.index(ref); rows = []
for j, n in enumerate(names):
    if j == jr: continue
    for sg in ["all", "rare", "frequent", "continues (remaining>0)"]:
        m = subs[sg]; d = E[m, jr] - E[m, j]
        w = W[:, m]; bs = (w @ d) / w.sum(1); lo, hi = ci(bs)
        try: p = wilcoxon(d, zero_method="wilcox").pvalue if np.any(d != 0) else 1.0
        except ValueError: p = 1.0
        rows.append(dict(reference=ref, system=n, subgroup=sg, n=int(m.sum()), mae_ref=E[m, jr].mean(), mae_sys=E[m, j].mean(), diff_ref_minus_sys=d.mean(), ci_lo=lo, ci_hi=hi, p=p))
D = pd.DataFrame(rows)
if len(D):
    o = np.argsort(D["p"].values); adj = np.empty(len(D)); run = 0
    for r_, i in enumerate(o): run = max(run, (len(D) - r_) * D["p"].values[i]); adj[i] = min(1, run)
    D["p_holm"] = adj
D.to_csv(os.path.join(a.out_dir, "rt_paired_vs_ref.csv"), index=False)
print(f"\n== paired MAE differences, reference = {ref} (diff > 0: system better than reference); Wilcoxon signed-rank, Holm over {len(D)} tests ==")
print(D.round(3).to_string(index=False))
