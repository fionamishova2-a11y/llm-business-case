#!/usr/bin/env python3
"""
score_ksweep.py: score the demonstration-count experiment (Base condition, tuning set).

Reads, from --dir (the tuning folder):
  test_predictions.csv   validation-day prefixes (sample_id, case_id, is_rare, lead_bucket, y_true_label)
  llm_sample_ids.csv     the tuning sample
  activities.json        allowed labels
  llm_predictions_k<k>.csv   one file per k (sample_id, raw, llm_pred_label), made with --tag k<k>

Pre-specified selection rule (fixed here, before any result exists): choose the SMALLEST k whose
accuracy is within one bootstrap standard error of the best k's accuracy (one-standard-error rule).
Answers are scored with strict parsing (exact JSON label match); invalid answers count as wrong.

Usage:  python score_ksweep.py --dir tuning_out --ks 2 4 8 16 32
"""
import argparse, json, os
import numpy as np, pandas as pd
from scipy.stats import binomtest


def strict_parse(raw, valid):
    try:
        obj = json.loads((raw or "").strip())
    except Exception:
        return "__INVALID__"
    p = obj.get("next_activity") if isinstance(obj, dict) else None
    return p if isinstance(p, str) and p in valid else "__INVALID__"


def mcnemar(a_ok, b_ok):
    b = int((a_ok & ~b_ok).sum()); c = int((~a_ok & b_ok).sum()); n = b + c
    return b, c, (1.0 if n == 0 else min(1.0, binomtest(min(b, c), n, 0.5).pvalue))


def holm(p):
    p = np.asarray(p, float); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(np.argsort(p)):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--ks", nargs="+", type=int, default=[2, 4, 8, 16, 32])
    ap.add_argument("--n-boot", type=int, default=2000); ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    act = json.load(open(os.path.join(a.dir, "activities.json")))
    valid = set(act["activities"]) | {act["eos_token"]}
    ids = pd.read_csv(os.path.join(a.dir, "llm_sample_ids.csv"))["sample_id"]
    tp = pd.read_csv(os.path.join(a.dir, "test_predictions.csv")).set_index("sample_id").loc[ids]
    y = tp["y_true_label"].astype(str).values
    case = tp["case_id"].values
    skey = np.array([f"{r}|{b}" for r, b in zip(tp["is_rare"].astype(str), tp["lead_bucket"].astype(str))])

    ok, inv = {}, {}
    for k in a.ks:
        d = pd.read_csv(os.path.join(a.dir, f"llm_predictions_k{k}.csv")).drop_duplicates("sample_id").set_index("sample_id").loc[ids]
        p = np.array([strict_parse(r, valid) for r in d["raw"].fillna("")])
        ok[k], inv[k] = (p == y), int((p == "__INVALID__").sum())

    rng = np.random.default_rng(a.seed)
    groups = [pd.Series(np.where(skey == s)[0]).groupby(case[skey == s]).apply(lambda v: v.values).tolist()
              for s in np.unique(skey)]
    boot = {k: [] for k in a.ks}
    for _ in range(a.n_boot):
        idx = np.concatenate([g[i] for g in groups for i in rng.integers(0, len(g), len(g))])
        for k in a.ks:
            boot[k].append(ok[k][idx].mean())

    rows = []
    for k in a.ks:
        lo, hi = np.percentile(boot[k], [2.5, 97.5])
        rows.append(dict(k=k, n=len(y), accuracy=ok[k].mean(), ci_lo=lo, ci_hi=hi, se=np.std(boot[k]), invalid=inv[k]))
    R = pd.DataFrame(rows)
    print("== accuracy by number of demonstrations (Base condition, tuning set) ==")
    print(R.round(3).to_string(index=False))

    adj = [(x, z) for x, z in zip(a.ks[1:], a.ks[:-1])]
    res = [mcnemar(ok[x], ok[z]) for x, z in adj]
    hp = holm([r[2] for r in res])
    print("\n== exact McNemar, each k against the next smaller k (Holm over these comparisons) ==")
    for (x, z), (b, c, p), q in zip(adj, res, hp):
        print(f"k={x:2d} vs k={z:2d}  diff={ok[x].mean() - ok[z].mean():+.3f}  b(larger-k only right)={b:4d} c(smaller-k only right)={c:4d}  p={p:.3g}  p_holm={q:.3g}")

    best = R.loc[R["accuracy"].idxmax()]
    chosen = int(R[R["accuracy"] >= best["accuracy"] - best["se"]]["k"].min())
    print(f"\nbest k = {int(best['k'])} (accuracy {best['accuracy']:.3f}, SE {best['se']:.3f})")
    print(f"one-standard-error rule -> chosen k = {chosen}")
    R.to_csv(os.path.join(a.dir, "ksweep_accuracy.csv"), index=False)
    json.dump({"chosen_k": chosen, "rule": "smallest k within one bootstrap SE of the best accuracy",
               "ks": a.ks, "seed": a.seed, "n_boot": a.n_boot}, open(os.path.join(a.dir, "ksweep_choice.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
