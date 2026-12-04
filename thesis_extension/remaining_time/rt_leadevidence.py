#!/usr/bin/env python3
"""
rt_leadevidence.py: empirical evidence for the lead-time buckets (after_dep, tight, normal, early, very_early).
Everything is computed inside Kaggle on cleaned_log.csv; only aggregate tables are written (no event data).

  1  distribution of the lead time (hours between the case's first event and the scheduled departure)
  2  outcome profile per fine lead-time bin (case duration, Earlybag share, events per case, last activity)
  3  data-driven cut-offs: a shallow decision tree on TRAIN (Feb 1-15), with a case bootstrap for stability
  4  held-out comparison of bucket schemes on TEST (Feb 17-20): duration R2, information gain for Earlybag and last activity
  5  evidence table per current bucket (the numbers that can go into a prompt or into the thesis)

Usage: python rt_leadevidence.py --log /kaggle/working/cleaned_log.csv --out-dir lead_evidence
"""
import argparse, os, json
import numpy as np, pandas as pd
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier

CASE, ACT, TS, DEP = "case:concept:name", "concept:name", "time:timestamp", "dep_scheduled_deptime"
CUR_EDGES = [0, 1, 3, 6]
CUR_NAMES = ["after_dep (<=0h)", "tight (0-1h)", "normal (1-3h)", "early (3-6h)", "very_early (>6h)"]

ap = argparse.ArgumentParser()
ap.add_argument("--log", required=True); ap.add_argument("--out-dir", default="lead_evidence")
ap.add_argument("--nrows", type=int, default=None); ap.add_argument("--boot", type=int, default=50)
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)
rng = np.random.default_rng(a.seed)

# ---------------- case table
df = pd.read_csv(a.log, usecols=[CASE, ACT, TS, DEP], nrows=a.nrows)
df[TS] = pd.to_datetime(df[TS]); df = df.sort_values([CASE, TS]).reset_index(drop=True)
df["eb"] = df[ACT].astype(str).str.startswith("Earlybag")
g = df.groupby(CASE, sort=False)
cs = pd.DataFrame({"start": g[TS].first(), "end": g[TS].last(), "n": g.size(), "eb": g["eb"].any(), "last_act": g[ACT].last(), "dep": g[DEP].first()})
def utc(s): return s.dt.tz_convert("UTC") if s.dt.tz is not None else s.dt.tz_localize("UTC")
cs["lead"] = ((pd.to_datetime(cs["dep"], utc=True) - utc(cs["start"])).dt.total_seconds() / 3600).clip(-24, 48)
cs["dur"] = (cs["end"] - cs["start"]).dt.total_seconds() / 60
cs["ldur"] = np.log1p(cs["dur"]); cs = cs[cs["n"] >= 2]
day = cs["start"].dt.day
tr, te = cs[day <= 15].copy(), cs[(day >= 17) & (day <= 20)].copy()
print(f"[cases] total {len(cs):,}  train {len(tr):,}  test {len(te):,}")

# ---------------- 1 distribution
q = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
D = pd.DataFrame({"quantile": q, "lead_h": tr["lead"].quantile(q).values}); D.to_csv(f"{a.out_dir}/1_lead_quantiles.csv", index=False)
print("\n== 1. lead time (h) quantiles, train =="); print(D.round(2).to_string(index=False))
share = pd.Series(np.digitize(tr["lead"], CUR_EDGES, right=True)).value_counts(normalize=True).sort_index()
print("share of train cases per current bucket:", {CUR_NAMES[i]: round(v, 3) for i, v in share.items()})

# ---------------- 2 fine bins
fine = [-24, -6, -3, -1, 0, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 18, 24, 48.01]
tr["fbin"] = pd.cut(tr["lead"], fine, right=True, include_lowest=True)
F = tr.groupby("fbin", observed=True).agg(n=("dur", "size"), median_dur_min=("dur", "median"), p90_dur_min=("dur", lambda x: x.quantile(.9)),
                                          earlybag_share=("eb", "mean"), mean_events=("n", "mean")).reset_index()
F["fbin"] = F["fbin"].astype(str); F.to_csv(f"{a.out_dir}/2_fine_bins.csv", index=False)
print("\n== 2. outcome profile by fine lead-time bin (train) =="); print(F.round(3).to_string(index=False))

# ---------------- 3 data-driven cut-offs
def tree_cuts(d, kind, leaves=5, min_leaf=2000):
    X = d[["lead"]].values
    m = DecisionTreeRegressor(max_leaf_nodes=leaves, min_samples_leaf=min_leaf, random_state=0).fit(X, d["ldur"]) if kind == "dur" else \
        DecisionTreeClassifier(max_leaf_nodes=leaves, min_samples_leaf=min_leaf, random_state=0).fit(X, d["eb"].astype(int))
    t = m.tree_; return sorted(float(x) for x in t.threshold[t.feature >= 0])
cuts = {k: tree_cuts(tr, k) for k in ["dur", "eb"]}
print("\n== 3. tree cut-offs (hours), train; current rule = 0, 1, 3, 6 ==")
for k, v in cuts.items(): print(f"  {k:3s}:", [round(x, 2) for x in v])
bt = {k: [] for k in cuts}
for b in range(a.boot):
    s = tr.iloc[rng.integers(0, len(tr), len(tr))]
    for k in cuts: bt[k].append(tree_cuts(s, k))
B = []
for k in cuts:
    for i in range(4):
        v = np.array([c[i] for c in bt[k] if len(c) > i]); 
        if len(v): B.append(dict(target=k, cut=i + 1, point=cuts[k][i] if len(cuts[k]) > i else np.nan, boot_median=np.median(v), boot_p25=np.percentile(v, 25), boot_p75=np.percentile(v, 75)))
pd.DataFrame(B).to_csv(f"{a.out_dir}/3_tree_cuts.csv", index=False); print(pd.DataFrame(B).round(2).to_string(index=False))

# ---------------- 4 held-out comparison of schemes
def assign(x, edges): return np.digitize(x, edges, right=True)
qedges = list(tr["lead"].quantile([.2, .4, .6, .8]).values)
schemes = {"none (1 group)": [], "current 0/1/3/6": CUR_EDGES, "quantiles (5)": qedges,
           "tree on duration": cuts["dur"][:4], "tree on earlybag": cuts["eb"][:4]}
top_last = tr["last_act"].value_counts().index[:15]
lab = lambda s: s.where(s.isin(top_last), "other")
def eval_scheme(edges):
    btr, bte = assign(tr["lead"], edges), assign(te["lead"], edges)
    mu = pd.Series(tr["ldur"].values).groupby(btr).mean(); pred = pd.Series(bte).map(mu).fillna(tr["ldur"].mean()).values
    r2 = 1 - ((te["ldur"].values - pred) ** 2).sum() / ((te["ldur"].values - te["ldur"].mean()) ** 2).sum()
    # information gain (bits/case) of knowing the group, held-out, train-estimated probabilities (add-1 smoothing)
    p_eb = pd.Series(tr["eb"].astype(float).values).groupby(btr).agg(["sum", "count"]); pe = ((p_eb["sum"] + 1) / (p_eb["count"] + 2))
    pg = np.clip(pd.Series(bte).map(pe).fillna(tr["eb"].mean()).values, 1e-6, 1 - 1e-6); yv = te["eb"].values.astype(float); p0 = tr["eb"].mean()
    ll = lambda p: -(yv * np.log2(p) + (1 - yv) * np.log2(1 - p)).mean(); ig_eb = ll(p0) - ll(pg)
    ytr, yte = lab(tr["last_act"]).values, lab(te["last_act"]).values; cats = sorted(set(ytr))
    ct = pd.crosstab(btr, ytr).reindex(columns=cats, fill_value=0) + 1; P = ct.div(ct.sum(axis=1), axis=0)
    marg = pd.Series(ytr).value_counts(normalize=True).reindex(cats).values
    ce = lambda probs: -np.mean([np.log2(max(probs[cats.index(y)] if y in cats else 1e-6, 1e-6)) for y in yte])
    cond = np.mean([np.log2(max((P.loc[b, y] if (b in P.index and y in cats) else (marg[cats.index(y)] if y in cats else 1e-6)), 1e-6)) for b, y in zip(bte, yte)])
    ig_last = ce(marg) + cond
    return dict(groups=len(set(btr)), r2_log_duration=r2, info_gain_earlybag_bits=ig_eb, info_gain_last_activity_bits=ig_last)
E = pd.DataFrame([dict(scheme=k, **eval_scheme(v)) for k, v in schemes.items()]); E.to_csv(f"{a.out_dir}/4_scheme_comparison.csv", index=False)
print("\n== 4. held-out comparison on test (higher = the grouping tells more) =="); print(E.round(4).to_string(index=False))

# ---------------- 5 evidence table (all splits' train cases) per current bucket
tr["bucket"] = [CUR_NAMES[i] for i in assign(tr["lead"], CUR_EDGES)]
T = tr.groupby("bucket").agg(n=("dur", "size"), median_dur_min=("dur", "median"), p90_dur_min=("dur", lambda x: x.quantile(.9)),
                             earlybag_share=("eb", "mean"), most_common_last=("last_act", lambda x: x.value_counts().index[0]),
                             most_common_last_share=("last_act", lambda x: x.value_counts(normalize=True).iloc[0])).reindex(CUR_NAMES)
T.to_csv(f"{a.out_dir}/5_evidence_per_bucket.csv"); print("\n== 5. evidence per current bucket (train) =="); print(T.round(3).to_string())
json.dump({"tree_cuts": cuts}, open(f"{a.out_dir}/cuts.json", "w"))
print("\n[done] tables in", a.out_dir)
