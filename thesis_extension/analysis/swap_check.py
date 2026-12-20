"""Counterfactual copying test: does the LLM follow the statistics block when its top entry is wrong?

llm_predictor_patched.py --local-swap-top exchanges the names of the two most common next activities in the
statistics block (numbers unchanged), so the block now names the second most common activity as the top one.
If the LLM copies the block, its answers move to the new top; if it uses its own knowledge, they stay.
Prints aggregates only.

Inputs (one row per sample prefix):
  --base     llm_predictions_<tag>.csv       the run with the correct block (sample_id, llm_pred_label)
  --swapped  llm_predictions_<tag>_swap.csv  the run with the swapped block
  --swaplog  swap_log_<tag>_swap.csv         written by the swapped run (sample_id, old_top, new_top)
  --truth    test_predictions.csv            (sample_id, y_true_label)
  --prompts  prompts_<tag>.jsonl             optional; excludes fallback prompts ("too few bags")
"""
import argparse, json
import pandas as pd

ap = argparse.ArgumentParser()
for k in ("base", "swapped", "swaplog", "truth"):
    ap.add_argument("--" + k, required=True)
ap.add_argument("--prompts", default=None)
ap.add_argument("--marker", default="too few bags")
a = ap.parse_args()
rd = lambda f: pd.read_csv(f, dtype={"sample_id": str}).drop_duplicates("sample_id").set_index("sample_id")
b, s, sl, tp = rd(a.base), rd(a.swapped), rd(a.swaplog), rd(a.truth)
ids = b.index.intersection(s.index).intersection(tp.index)
x = pd.DataFrame({"base": b.loc[ids, "llm_pred_label"], "sw": s.loc[ids, "llm_pred_label"], "y": tp.loc[ids, "y_true_label"]})
x = x.join(sl[["old_top", "new_top"]], how="left")
x["swapped"] = x["new_top"].fillna("") != ""
if a.prompts:
    P = {}
    with open(a.prompts) as f:
        for line in f:
            r = json.loads(line); P[str(r["sample_id"])] = r["prompt"]
    x["fallback"] = [a.marker in P[i] for i in x.index]


def report(name, d):
    d = d[d.swapped]
    n = len(d)
    if not n:
        print(name, ": no swapped prefixes"); return
    f = lambda m: f"{int(m.sum())} ({m.mean():.3f})"
    print(f"\n== {name} | prefixes with a swapped block: {n}")
    print("  correct block : answer = true top entry", f(d.base == d.old_top), "| accuracy", f(d.base == d.y))
    print("  swapped block : answer = NEW top (planted)", f(d.sw == d.new_top), "| answer = OLD top (kept the truth)", f(d.sw == d.old_top),
          "| other", f((d.sw != d.new_top) & (d.sw != d.old_top)), "| accuracy", f(d.sw == d.y))
    both = d[d.base == d.old_top]
    print(f"  among the {len(both)} where the correct-block run gave the true top: follows the planted top {both.sw.eq(both.new_top).mean():.3f}, keeps the old top {both.sw.eq(both.old_top).mean():.3f}")


report("all prefixes", x)
if a.prompts:
    report("non-fallback prompts", x[~x.fallback])
