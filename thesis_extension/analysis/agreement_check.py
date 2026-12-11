"""Copying check: how often does an LLM answer equal the lookup answer?

Compares the answers of an LLM given count statistics (e.g. airport statistics) with the
answers of the count-based lookup built from the same statistics (no model).
Prints aggregates only, so nothing from the confidential log is shown.

Inputs (written by the other scripts of this folder, one row per sample prefix):
  --lookup   llm_predictions_lk_<scheme>.csv   (lookup_sample.py; columns sample_id, llm_pred_label)
  --llm      llm_predictions_<tag>.csv         (llm_predictor_patched.py; columns sample_id, llm_pred_label)
  --truth    test_predictions.csv              (sample_id, y_true_label)
  --prompts  prompts_<tag>.jsonl               (optional; one JSON per line with sample_id and prompt)

A prompt "falls back" when the statistics block says "too few bags": fewer than 20 training bags
share the last activity and the airport, so the block shows all airports instead. With --prompts the
agreement is also reported for the non-fallback prompts.

Example:
  python agreement_check.py --lookup nap_w_all/llm_predictions_lk_last_airport.csv \
      --llm nap_w_all/llm_predictions_ds_airport.csv --truth nap_w_all/test_predictions.csv \
      --prompts nap_w_all/prompts_ds_airport.jsonl
"""
import argparse
import json
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--lookup", required=True)
ap.add_argument("--llm", required=True)
ap.add_argument("--truth", required=True)
ap.add_argument("--prompts", default=None)
ap.add_argument("--marker", default="too few bags", help="text that marks a fallback prompt")
a = ap.parse_args()

rd = lambda f: pd.read_csv(f, dtype={"sample_id": str}).drop_duplicates("sample_id").set_index("sample_id")
ds, lk, tp = rd(a.llm), rd(a.lookup), rd(a.truth)
ids = ds.index.intersection(lk.index).intersection(tp.index)
assert len(ids) == len(ds) == len(lk), "the files must cover the same sample prefixes"
x = pd.DataFrame({"llm": ds.loc[ids, "llm_pred_label"].values, "lk": lk.loc[ids, "llm_pred_label"].values,
                  "y": tp.loc[ids, "y_true_label"].values}, index=ids)
x["agree"] = x.llm == x.lk
x["llm_ok"] = x.llm == x.y
x["lk_ok"] = x.lk == x.y


def report(name, d):
    dif = d[~d.agree]
    print(f"{name}: n = {len(d)} | agreement {d.agree.mean():.3f} ({int(d.agree.sum())}/{len(d)}) | differing {len(dif)}: "
          f"LLM right {int(dif.llm_ok.sum())}, lookup right {int(dif.lk_ok.sum())}, neither {int((~dif.llm_ok & ~dif.lk_ok).sum())}")


report("all prefixes", x)
if a.prompts:
    P = {}
    with open(a.prompts) as f:
        for line in f:
            r = json.loads(line)
            P[str(r["sample_id"])] = r["prompt"]
    x["fallback"] = [a.marker in P[i] for i in x.index]
    print(f"fallback prompts: {int(x.fallback.sum())} of {len(x)}")
    report("non-fallback prompts", x[~x.fallback])
