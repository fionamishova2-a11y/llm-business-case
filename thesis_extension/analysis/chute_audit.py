"""Chute audit: how well does the flight determine the first chute of a bag?
Runs inside Kaggle only. Prints counts and shares only (no ids, no rows, no files written).
Usage: python chute_audit.py --log cleaned_log.csv   (the raw log; works with cleaned_log.csv too)
"""
import argparse
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--log", default="luggage_log.csv")
a, _ = ap.parse_known_args()   # also works when pasted into a notebook cell
C, A, T = "case:concept:name", "concept:name", "time:timestamp"
FL = ["dep_airline", "dep_flightnumb", "dep_scheduled_deptime"]
df = pd.read_csv(a.log, usecols=[C, A, T, "dep_airport"] + FL,
                 dtype={C: str, "dep_airline": str, "dep_airport": str, "dep_flightnumb": str})
for c in ("dep_airline", "dep_airport", "dep_flightnumb"):
    df[c] = df[c].str.strip()
df["t"] = pd.to_datetime(df[T], utc=True)
ch = df[df[A].str.startswith("Chute")].sort_values([C, "t"], kind="stable")
first = ch.drop_duplicates(C).copy()                    # first chute event of each bag
first["chute"] = first[A]
first["flight"] = first[FL].astype(str).agg("|".join, axis=1)
first["test"] = first["t"] >= pd.Timestamp("2018-02-17", tz="UTC")
print("bags with a chute event:", len(first), "| flights:", first["flight"].nunique())
print("chute shares:", first["chute"].value_counts(normalize=True).round(3).to_dict())

def loo(d, key):
    """Leave-one-out accuracy of 'predict the most common chute of the other bags with the same key'.
    Only bags with at least one other bag in the group; ties count as wrong."""
    g = d.groupby([key, "chute"]).size().rename("n").reset_index()
    g = g.sort_values([key, "n"], ascending=[True, False])
    top = g.groupby(key).nth(0).set_index(key)
    sec = g.groupby(key).nth(1).set_index(key)["n"]
    tot = d.groupby(key).size()
    t = pd.DataFrame({"top_c": top["chute"], "top_n": top["n"], "sec_n": sec, "tot": tot}).fillna({"sec_n": 0})
    t = t[t["tot"] >= 2]
    # a bag with the top chute is right if, after removing it, the top still beats the runner-up
    n_top = t["top_n"]; n_sec = t["sec_n"]
    right_top = (n_top - 1 > n_sec) * n_top            # bags whose own chute is the top chute
    correct = right_top.sum()
    return correct / t["tot"].sum(), int(t["tot"].sum()), len(t)

def report(d, name):
    print("\n==", name, "| bags:", len(d))
    d = d.copy()
    d["all"] = "all"
    for key, lab in (("all", "overall most common chute"), ("dep_airport", "departure airport"),
                     ("dep_airline", "airline"), ("flight", "the flight itself")):
        acc, nb, ng = loo(d, key)
        print(f"{lab:28s} accuracy {acc:.3f}  ({nb} bags in {ng} groups)")
    big = d.groupby("flight")["chute"].transform("size") >= 10
    acc, nb, ng = loo(d[big], "flight")
    print(f"{'the flight (flights >= 10 bags)':28s} accuracy {acc:.3f}  ({nb} bags in {ng} flights)")
    fl = d.groupby("flight")["chute"].agg(["nunique", "size"])
    fl = fl[fl["size"] >= 10]
    print("flights >= 10 bags:", len(fl), "| number of different chutes per flight:", fl["nunique"].value_counts().sort_index().to_dict())

report(first, "whole log")
report(first[first["test"]], "test days only (17-20 Feb)")
