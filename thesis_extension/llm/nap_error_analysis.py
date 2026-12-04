#!/usr/bin/env python3
"""Where does a next-activity model fail?  Runs on a saved test_predictions.csv (no log, no GPU needed).
Usage: python nap_error_analysis.py --pred lstm_loc_out/test_predictions.csv [--meta lstm_real_out/test_predictions.csv] [--out nap_errors]
(--meta supplies lead_bucket, which is stored only in the first LSTM's file; optional.)"""
import argparse, os
import numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("--pred", required=True); ap.add_argument("--meta", default=None); ap.add_argument("--out", default="nap_errors")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
d = pd.read_csv(a.pred, dtype={"sample_id": str})
if a.meta and "lead_bucket" not in d:
    m = pd.read_csv(a.meta, dtype={"sample_id": str}, usecols=["sample_id", "lead_bucket"]); d = d.merge(m, on="sample_id", how="left")
d["ok"] = d.y_true_label == d.y_pred_label; n_err = int((~d.ok).sum())
fam = lambda s: s.split("_(")[0] if "_(" in s else s
d["fam_true"], d["fam_pred"] = d.y_true_label.map(fam), d.y_pred_label.map(fam)
print(f"accuracy {d.ok.mean():.4f}  ({len(d):,} prefixes, {n_err:,} errors)\n")

E = d[~d.ok]
# 1. errors by true label
g = d.groupby("y_true_label").agg(n=("ok", "size"), errors=("ok", lambda x: int((~x).sum())), recall=("ok", "mean"))
g["share_of_all_errors"] = g.errors / n_err; g = g.sort_values("errors", ascending=False); g["cum_share"] = g.share_of_all_errors.cumsum()
print("== errors by TRUE activity (top 15) =="); print(g.head(15).round(3).to_string())
# 2. top confusions
c = E.groupby(["y_true_label", "y_pred_label"]).size().sort_values(ascending=False).rename("n").reset_index(); c["share"] = c.n / n_err; c["cum"] = c.share.cumsum()
print("\n== top 15 confusions (true -> predicted) =="); print(c.head(15).round(3).to_string(index=False))
# 3. kinds of error
same_fam = (E.fam_true == E.fam_pred).mean(); eos_missed = (E.y_true_label == "[EOS]").mean(); eos_false = (E.y_pred_label == "[EOS]").mean()
print(f"\n== kinds of error ==\nsame activity family, other sorter/place: {same_fam:.3f}\ntrue next is [EOS] (case ended, model predicted more): {eos_missed:.3f}\npredicted [EOS] but the case continued: {eos_false:.3f}")
# 4. what accuracy would be if the biggest confusions were resolved
for k in (5, 10, 20): print(f"if the top {k} confusion pairs were all fixed: accuracy would be {d.ok.mean() + c.n.head(k).sum() / len(d):.4f}")
# 5. by prefix length, rarity, lead
d["len_bin"] = pd.cut(d.prefix_len, [0, 1, 2, 3, 4, 6, 10, 20, 1000], labels=["1", "2", "3", "4", "5-6", "7-10", "11-20", ">20"])
for col in ["len_bin", "is_rare"] + (["lead_bucket"] if "lead_bucket" in d else []):
    t = d.groupby(col, observed=True).agg(n=("ok", "size"), accuracy=("ok", "mean")); print(f"\n== accuracy by {col} =="); print(t.round(3).to_string())
# 6. concentration: how many distinct (last activity -> true next) situations hold the errors
d["last_act"] = d.prefix.str.rsplit(" | ", n=1).str[-1]
s = E.assign(last_act=d.loc[E.index, "last_act"]).groupby("last_act").size().sort_values(ascending=False)
print("\n== errors by LAST observed activity (top 10) =="); print((s.head(10) / n_err).round(3).to_string())
g.to_csv(os.path.join(a.out, "errors_by_true_label.csv")); c.to_csv(os.path.join(a.out, "confusions.csv"), index=False)
