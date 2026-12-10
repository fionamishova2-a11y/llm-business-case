"""Transition statistics of the TRAINING split (Feb 1-15) keyed by last activity and flight airport / airline.
Also writes the airport and airline of each frozen-sample case. Runs inside Kaggle only.
Usage: python build_flight_stats.py --log cleaned_log.csv --sample-ids llm_sample_ids.csv --out flight_stats.json --sample-out sample_flight.csv"""
import argparse, json
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--log", required=True); ap.add_argument("--sample-ids", required=True)
ap.add_argument("--out", default="flight_stats.json"); ap.add_argument("--sample-out", default="sample_flight.csv")
a = ap.parse_args()
C, A, T = "case:concept:name", "concept:name", "time:timestamp"
df = pd.read_csv(a.log, usecols=[C, A, T, "dep_airline", "dep_airport"], dtype={C: str, "dep_airline": str, "dep_airport": str})   # case ids as text, to match the sample ids
df["dep_airline"] = df["dep_airline"].str.strip(); df["dep_airport"] = df["dep_airport"].str.strip()
df["t"] = pd.to_datetime(df[T])
df = df.sort_values([C, "t"], kind="stable").reset_index(drop=True)
df["to"] = df.groupby(C)[A].shift(-1).fillna("[EOS]")
st = df.groupby(C)["t"].transform("min")
df["train"] = (st.dt.year == 2018) & (st.dt.month == 2) & (st.dt.day <= 15)
tr = df[df["train"]]
print("training cases:", tr[C].nunique(), "| training events:", len(tr), "(expected 277763 / 1197078)")
out = {"last": {}, "last_airport": {}, "last_airline": {}}
for (x, b), n in tr.groupby([A, "to"]).size().items():
    out["last"].setdefault(x, {})[b] = int(n)
for key, col in (("last_airport", "dep_airport"), ("last_airline", "dep_airline")):
    for (x, f, b), n in tr.groupby([A, col, "to"]).size().items():
        out[key].setdefault(x, {}).setdefault(str(f), {})[b] = int(n)
json.dump(out, open(a.out, "w"), indent=1, sort_keys=True)
ids = pd.read_csv(a.sample_ids, dtype=str)["sample_id"]
cases = pd.Series(ids.str.rsplit("#", n=1).str[0].unique(), name="case_id")
first = df.drop_duplicates(C).set_index(C)[["dep_airline", "dep_airport"]]
miss = [c for c in cases if c not in first.index]
assert not miss, "sample cases missing from the log: %s" % miss[:3]
first.loc[cases].reset_index().rename(columns={C: "case_id"}).to_csv(a.sample_out, index=False)
print("wrote", a.out, "and", a.sample_out, "(", len(cases), "sample cases )")
