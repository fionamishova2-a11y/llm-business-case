"""Lookup-table baselines on the frozen 1,000-prefix sample, in the llm_predictions_<cond>.csv format that nap_weighted.py reads.
Fit on Feb 1-15 only (same rule and back-off as lookup_test.py). Runs inside Kaggle only.
Usage: python lookup_sample.py --log cleaned_log.csv --dir nap_w_all --out-dir nap_w_all
Writes <out-dir>/llm_predictions_lk_<scheme>.csv  (sample_id, run, raw, llm_pred_label)."""
import argparse, json, os, sys
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--log", required=True); ap.add_argument("--dir", required=True); ap.add_argument("--out-dir", required=True)
ap.add_argument("--min-n", type=int, default=5); ap.add_argument("--nrows", type=int, default=None)
a = ap.parse_args()
C, A, T, D = "case:concept:name", "concept:name", "time:timestamp", "dep_scheduled_deptime"
FL = ["dap_schen_ind", "dap_geog_area", "dep_airline", "dep_airport"]
df = pd.read_csv(a.log, usecols=[C, A, T, D] + FL, nrows=a.nrows, dtype={**{x: str for x in FL}, C: str})
df["t"] = pd.to_datetime(df[T]); df["tu"] = pd.to_datetime(df[T], utc=True); df["du"] = pd.to_datetime(df[D], utc=True)
df = df.sort_values([C, "t"], kind="mergesort").reset_index(drop=True)
g = df.groupby(C, sort=False)
df["n"] = g[A].transform("size"); df = df[df["n"] >= 2].reset_index(drop=True)
g = df.groupby(C, sort=False)
df["k"] = g.cumcount() + 1
df["y"] = g[A].shift(-1).fillna("[EOS]")
df["prev"] = g[A].shift(1).fillna("[START]")
df["lead"] = (g["du"].transform("first") - g["tu"].transform("first")).dt.total_seconds() / 3600.0
st = g["t"].transform("first")
df["day"] = np.where((st.dt.year == 2018) & (st.dt.month == 2), st.dt.day, -1)
df["lead_new"] = pd.cut(df["lead"], [-np.inf, 0, 2.1, 3.85, 4.6, 7.32, np.inf], labels=list("abcdef")).astype(str)
df = df.rename(columns={A: "last"})
tr = df[(df["day"] >= 1) & (df["day"] <= 15)]
ids = pd.read_csv(os.path.join(a.dir, "llm_sample_ids.csv"), dtype=str)["sample_id"].tolist()
q = pd.DataFrame({"sample_id": ids})
q[[C, "k"]] = q["sample_id"].str.rsplit("#", n=1, expand=True); q["k"] = q["k"].astype(int)
sm = q.merge(df, on=[C, "k"], how="left")
assert len(sm) == len(ids) and sm["last"].notna().all(), "some sample prefixes not found in the log"
tp = pd.read_csv(os.path.join(a.dir, "test_predictions.csv"), dtype={"sample_id": str}).set_index("sample_id").loc[ids]
tcol = next(c for c in ["target", "y_true_label", "true", "y_true", "next_activity"] if c in tp.columns)
assert (tp[tcol].astype(str).values == sm["y"].values).all(), "true labels in the log differ from test_predictions.csv"
print(f"{len(ids)} sample prefixes found; true labels match test_predictions.csv ({tcol})")

def fit(cols):
    t = tr.groupby(cols + ["y"]).size().rename("c").reset_index()
    tot = t.groupby(cols)["c"].sum().rename("tot").reset_index()
    best = t.sort_values("c", ascending=False).drop_duplicates(cols)[cols + ["y"]].rename(columns={"y": "p"})
    return best.merge(tot, on=cols)

major = tr["y"].mode()[0]
b = fit(["last"]).rename(columns={"p": "pb"})[["last", "pb"]]
sm = sm.merge(b, on="last", how="left"); sm["pb"] = sm["pb"].fillna(major)
S = {"majority": None, "last": ["last"], "last_prev": ["last", "prev"], "last_lead": ["last", "lead_new"],
     "last_airline": ["last", "dep_airline"], "last_airport": ["last", "dep_airport"],
     "last_lead_airline": ["last", "lead_new", "dep_airline"]}
y = sm["y"].values
for name, cols in S.items():
    if cols is None: pred = np.full(len(sm), major); used = 1.0
    else:
        x = sm[cols].merge(fit(cols), on=cols, how="left")
        use = (x["tot"].fillna(0) >= a.min_n).values
        pred = np.where(use, x["p"].values, sm["pb"].values); used = use.mean()
    pd.DataFrame({"sample_id": ids, "run": 0, "raw": [json.dumps({"next_activity": p}) for p in pred],
                  "llm_pred_label": pred, "own_table": (use if cols is not None else np.ones(len(sm), bool))}).to_csv(os.path.join(a.out_dir, f"llm_predictions_lk_{name}.csv"), index=False)
    print(f"{name:18s} own table used {used:.2f} | raw sample accuracy {np.mean(pred == y):.3f}")
