"""Copying check: how often does an LLM answer equal the lookup answer?

Compares the answers of an LLM given count statistics (e.g. airport statistics) with the
answers of the count-based lookup that was built from the same statistics (no model).
Reports only aggregates, so nothing from the confidential log is printed.

Inputs (both are written by the other scripts of this folder, one row per sample prefix):
  --lookup  llm_predictions_lk_<scheme>.csv  (lookup_sample.py; columns sample_id, llm_pred_label, own_table)
  --llm     llm_predictions_<tag>.csv        (llm_predictor_patched.py; columns sample_id, llm_pred_label)
  --truth   test_predictions.csv             (optional; gives accuracy where the two disagree)

"own_table" is True when the lookup used its own (last activity, airport) row, i.e. the row had at least
--min-n (20) training cases. The other prompts fall back to the less specific table; they are reported
separately because the LLM sees the same fallback in its prompt.

Example:
  python agreement_check.py --lookup lk/llm_predictions_lk_last_airport.csv --llm nap_w_all/llm_predictions_ds_airport.csv \
      --truth lstm_real_out/test_predictions.csv
"""
import argparse
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--lookup", required=True)
ap.add_argument("--llm", required=True)
ap.add_argument("--truth", default=None)
ap.add_argument("--n-boot", type=int, default=2000)
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()

rd = lambda f: pd.read_csv(f, dtype={"sample_id": str}).drop_duplicates("sample_id").set_index("sample_id")
lk, ll = rd(a.lookup), rd(a.llm)
ids = lk.index.intersection(ll.index)
assert len(ids) == len(lk) == len(ll), "the two files must cover the same sample prefixes"
lk, ll = lk.loc[ids], ll.loc[ids]
same = (lk["llm_pred_label"].astype(str).values == ll["llm_pred_label"].astype(str).values)
own = lk["own_table"].astype(str).str.lower().eq("true").values if "own_table" in lk.columns else np.ones(len(ids), bool)

def ci(x, seed):
    # cases are not available here, so prefixes are resampled; the sample has about 1.2 prefixes per case
    r = np.random.default_rng(seed)
    m = [x[r.integers(0, len(x), len(x))].mean() for _ in range(a.n_boot)]
    return np.percentile(m, [2.5, 97.5])

print(f"prefixes: {len(ids)}")
lo, hi = ci(same.astype(float), a.seed)
print(f"LLM answer equals lookup answer: {same.sum()}/{len(same)} = {same.mean():.3f} (95% CI {lo:.3f} to {hi:.3f})")
if "own_table" in lk.columns:
    print(f"  own table used (no fallback): {same[own].sum()}/{own.sum()} = {same[own].mean():.3f}")
    print(f"  fallback prompts:             {same[~own].sum()}/{(~own).sum()} = {same[~own].mean():.3f}")
if a.truth:
    tp = rd(a.truth).loc[ids]
    tcol = next(c for c in ["target", "y_true_label", "true", "y_true", "next_activity"] if c in tp.columns)
    y = tp[tcol].astype(str).values
    pl, pm = lk["llm_pred_label"].astype(str).values, ll["llm_pred_label"].astype(str).values
    d = ~same
    print(f"accuracy overall: lookup {np.mean(pl == y):.3f}, LLM {np.mean(pm == y):.3f}")
    if d.any():
        print(f"where they disagree (n={d.sum()}): lookup correct {np.mean(pl[d] == y[d]):.3f}, LLM correct {np.mean(pm[d] == y[d]):.3f}")
