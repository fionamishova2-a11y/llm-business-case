"""Build flight_context.csv (case_id, flight_line) from the cleaned log. Runs inside Kaggle only.
Usage: python make_flight_context.py --log /kaggle/working/cleaned_log.csv --out flight_context.csv"""
import argparse
import pandas as pd
ap = argparse.ArgumentParser()
ap.add_argument("--log", required=True); ap.add_argument("--out", default="flight_context.csv")
a = ap.parse_args()
COLS = ["case:concept:name", "dep_airline", "dep_airport", "dap_schen_ind", "dap_geog_area"]
df = pd.read_csv(a.log, usecols=COLS, dtype=str)
f = df.drop_duplicates("case:concept:name", keep="first")
line = ("Flight context: airline " + f["dep_airline"] + ", departure airport " + f["dep_airport"] +
        ", Schengen indicator " + f["dap_schen_ind"] + ", geographic area " + f["dap_geog_area"] + ".")
pd.DataFrame({"case_id": f["case:concept:name"].values, "flight_line": line.values}).to_csv(a.out, index=False)
print(len(f), "cases written to", a.out); print(line.iloc[0])
