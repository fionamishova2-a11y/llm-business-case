#!/usr/bin/env python3
"""
analyze_llm_v2.py: Task 2/3 analysis on the frozen sample.

  * strict rescoring of the stored raw LLM answers (exact JSON label match),
  * accuracy and macro-F1 (49 classes, absent classes = 0) with case-level
    stratified bootstrap CIs, overall and per subgroup,
  * exact two-sided McNemar tests (b and c reported), with Holm correction inside
    the CONFIRMATORY family (Inject vs Control and Inject vs Base, overall and in
    each bucket); every other contrast is exploratory and labelled as such,
  * optional second LSTM (e.g. the LSTM with lead time) as an extra comparator,
  * optional exploratory split of the early bucket (--split-early-at 4),
  * CSV outputs and a manifest (arguments, input hashes, versions) for traceability.

Inputs in --dir:
  test_predictions.csv   sample_id, case_id, is_rare, lead_bucket, lead_hours (optional),
                         y_true_label, y_pred_label
  activities.json        {"activities": [...49 incl. [EOS]...], "eos_token": "[EOS]"}
  llm_sample_ids.csv     sample_id (the frozen sample)
  llm_predictions_<cond>.csv for each condition (sample_id, raw, llm_pred_label);
                         the file name pattern is set with --pred-pattern

Example:
  python analyze_llm_v2.py --dir lstm_real_out --conds base control inject \
      --pred-pattern "gemini_{cond}.csv" --tag gemini \
      --lstm2 lstm_leadtime_out/test_predictions.csv --split-early-at 4
"""
import argparse, hashlib, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import binomtest

BUCKETS = ["after_dep", "tight", "normal", "early", "very_early"]


def strict_parse(raw, valid):
    try:
        obj = json.loads((raw or "").strip())
    except Exception:
        return "__INVALID__"
    pred = obj.get("next_activity") if isinstance(obj, dict) else None
    return pred if isinstance(pred, str) and pred in valid else "__INVALID__"


def md5_16(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()[:16]


def mcnemar_exact(a_ok, b_ok):
    b = int(np.sum(a_ok & ~b_ok)); c = int(np.sum(~a_ok & b_ok)); n = b + c
    p = 1.0 if n == 0 else binomtest(min(b, c), n, 0.5).pvalue
    return b, c, min(1.0, p)


def holm(pvals):
    pvals = np.asarray(pvals, float); m = len(pvals)
    order = np.argsort(pvals); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i]); adj[i] = min(1.0, run)
    return adj


def macro_f1_int(y, p, k):
    """y, p integer class ids; p == k means 'invalid' (counts as a miss, no class)."""
    hit = y == p
    tp = np.bincount(y[hit], minlength=k)[:k]
    cy = np.bincount(y, minlength=k)[:k]
    cp = np.bincount(p, minlength=k + 1)[:k]
    d = cy + cp
    return float(np.where(d > 0, 2 * tp / np.maximum(d, 1), 0.0).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--conds", nargs="+", default=["base", "control", "inject"])
    ap.add_argument("--pred-pattern", default="llm_predictions_{cond}.csv")
    ap.add_argument("--tag", default="llm")
    ap.add_argument("--lstm2", default=None, help="test_predictions.csv of a second LSTM (e.g. with lead time)")
    ap.add_argument("--lstm2-name", default="LSTM+lead")
    ap.add_argument("--true-col", default="y_true_label"); ap.add_argument("--lstm-col", default="y_pred_label")
    ap.add_argument("--case-col", default="case_id"); ap.add_argument("--bucket-col", default="lead_bucket")
    ap.add_argument("--rare-col", default="is_rare"); ap.add_argument("--hours-col", default="lead_hours")
    ap.add_argument("--confirm-buckets", nargs="+", default=BUCKETS,
                    help="buckets whose Inject contrasts are confirmatory (chapter text: all five)")
    ap.add_argument("--split-early-at", type=float, default=None, help="exploratory split of 'early' (hours)")
    ap.add_argument("--n-boot", type=int, default=2000); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or a.dir

    tp_path = os.path.join(a.dir, "test_predictions.csv")
    tp = pd.read_csv(tp_path).set_index("sample_id")
    act = json.load(open(os.path.join(a.dir, "activities.json")))
    classes = sorted(set(act["activities"]) | {act["eos_token"]}); K = len(classes)
    cid = {c: i for i, c in enumerate(classes)}; valid = set(classes)
    ids = pd.read_csv(os.path.join(a.dir, "llm_sample_ids.csv"))["sample_id"]
    s = tp.loc[ids]
    n = len(s)
    y = s[a.true_col].astype(str).values
    yi = np.array([cid[v] for v in y])
    case = s[a.case_col].values
    bucket = s[a.bucket_col].astype(str).values
    rare = s[a.rare_col].astype(str).str.lower().isin(["true", "1"]).values
    print(f"sample {n} | classes {K} | cases {len(set(case))} | seed {a.seed} | n_boot {a.n_boot}")

    preds, files = {"LSTM": s[a.lstm_col].astype(str).values}, {"test_predictions": tp_path}
    if a.lstm2:
        t2 = pd.read_csv(a.lstm2).set_index("sample_id").loc[ids]
        assert (t2[a.true_col].astype(str).values == y).all(), "second LSTM file has different true labels"
        preds[a.lstm2_name] = t2[a.lstm_col].astype(str).values; files["lstm2"] = a.lstm2

    print("\n== strict rescoring of stored LLM answers ==")
    for c in a.conds:
        path = os.path.join(a.dir, a.pred_pattern.format(cond=c)); files[c] = path
        d = pd.read_csv(path).drop_duplicates("sample_id").set_index("sample_id").loc[ids]
        strict = np.array([strict_parse(r, valid) for r in d["raw"].fillna("")])
        old = d["llm_pred_label"].astype(str).values
        print(f"{c:9s} invalid reported={int((old == '__INVALID__').sum()):4d} strict={int((strict == '__INVALID__').sum()):4d} "
              f"| predictions changed by strict parsing={int((strict != old).sum()):4d} "
              f"| acc reported={np.mean(old == y):.3f} strict={np.mean(strict == y):.3f}")
        preds[c] = strict
    names = list(preds)
    ok = {k: (p == y) for k, p in preds.items()}
    pi = {k: np.array([cid.get(v, K) for v in p]) for k, p in preds.items()}

    # subgroups
    sub = {"all": np.ones(n, bool)}
    for b in BUCKETS: sub[b] = bucket == b
    sub["rare"], sub["frequent"] = rare, ~rare
    if a.split_early_at is not None and a.hours_col in s.columns:
        h = s[a.hours_col].astype(float).values; e = bucket == "early"
        sub[f"early<={a.split_early_at:g}h"] = e & (h <= a.split_early_at)
        sub[f"early>{a.split_early_at:g}h"] = e & (h > a.split_early_at)
    sub = {g_: m for g_, m in sub.items() if m.any()}          # drop empty subgroups
    for g_, m in sub.items():
        if g_ != "all":
            print(f"  subgroup {g_:14s} n={int(m.sum())}")

    # tests ------------------------------------------------------------------
    conf_pairs = [(x, z) for x, z in [("inject", "control"), ("inject", "base")] if x in ok and z in ok]
    conf_groups = ["all"] + [b for b in a.confirm_buckets if b in sub]
    rows = []
    def add(family, x, z, g_):
        m = sub[g_]
        if m.sum() == 0: return
        b, c, p = mcnemar_exact(ok[x][m], ok[z][m])
        rows.append(dict(family=family, contrast=f"{x} vs {z}", subgroup=g_, n=int(m.sum()),
                         acc_first=ok[x][m].mean(), acc_second=ok[z][m].mean(),
                         diff=ok[x][m].mean() - ok[z][m].mean(), b_first_only=b, c_second_only=c, p=p))
    for x, z in conf_pairs:
        for g_ in conf_groups: add("confirmatory", x, z, g_)
    done = {(r["contrast"], r["subgroup"]) for r in rows}
    for i, x in enumerate(names):
        for z in names[i + 1:]:
            for g_ in sub:
                if (f"{x} vs {z}", g_) in done or (f"{z} vs {x}", g_) in done: continue
                add("exploratory", x, z, g_)
    T = pd.DataFrame(rows)
    for fam in T["family"].unique():
        idx = T["family"] == fam
        T.loc[idx, "p_holm"] = holm(T.loc[idx, "p"].values)
    print(f"\n== exact McNemar (two-sided); Holm within each family; confirmatory family size = {int((T.family == 'confirmatory').sum())} ==")
    print(T[T.family == "confirmatory"].round(4).to_string(index=False))

    # bootstrap --------------------------------------------------------------
    rng = np.random.default_rng(a.seed)
    skey = np.array([f"{r}|{b}" for r, b in zip(rare, bucket)])
    groups = []
    for sk in np.unique(skey):
        pos = np.where(skey == sk)[0]
        by_case = pd.Series(pos).groupby(case[pos]).apply(lambda v: v.values).tolist()
        groups.append(by_case)
    acc_b = {(k, g_): [] for k in names for g_ in sub}
    f1_b = {k: [] for k in names}
    for _ in range(a.n_boot):
        idx = np.concatenate([units[i] for units in groups
                              for i in rng.integers(0, len(units), len(units))])
        for k in names:
            okk = ok[k][idx]
            for g_, m in sub.items():
                mm = m[idx]
                acc_b[(k, g_)].append(okk[mm].mean() if mm.any() else np.nan)
            f1_b[k].append(macro_f1_int(yi[idx], pi[k][idx], K))
    ci = lambda v: tuple(np.nanpercentile(v, [2.5, 97.5]))

    print("\n== accuracy with 95% bootstrap CI (cases resampled within strata) ==")
    A = []
    for g_, m in sub.items():
        for k in names:
            lo, hi = ci(acc_b[(k, g_)])
            A.append(dict(subgroup=g_, n=int(m.sum()), model=k, acc=ok[k][m].mean(), ci_lo=lo, ci_hi=hi))
    A = pd.DataFrame(A)
    print(A.pivot(index="subgroup", columns="model", values="acc").round(3).loc[list(sub)].to_string())

    print("\n== macro-F1 (49 classes, absent classes = 0), overall, with 95% CI ==")
    F = []
    for k in names:
        lo, hi = ci(f1_b[k])
        F.append(dict(model=k, macro_f1=macro_f1_int(yi, pi[k], K), ci_lo=lo, ci_hi=hi,
                      invalid=int((pi[k] == K).sum()), classes_absent_in_sample=int(K - len(set(yi)))))
    F = pd.DataFrame(F); print(F.round(3).to_string(index=False))

    print("\n== paired accuracy differences with 95% bootstrap CI (confirmatory contrasts) ==")
    D = []
    for x, z in conf_pairs:
        for g_ in conf_groups:
            d = np.array(acc_b[(x, g_)]) - np.array(acc_b[(z, g_)]); lo, hi = ci(d)
            D.append(dict(contrast=f"{x} - {z}", subgroup=g_, diff=ok[x][sub[g_]].mean() - ok[z][sub[g_]].mean(), ci_lo=lo, ci_hi=hi))
        d = np.array(f1_b[x]) - np.array(f1_b[z]); lo, hi = ci(d)
        D.append(dict(contrast=f"{x} - {z} (macro-F1)", subgroup="all", diff=macro_f1_int(yi, pi[x], K) - macro_f1_int(yi, pi[z], K), ci_lo=lo, ci_hi=hi))
    D = pd.DataFrame(D); print(D.round(3).to_string(index=False))

    # outputs ------------------------------------------------------------------
    os.makedirs(out, exist_ok=True)
    T.to_csv(os.path.join(out, f"analysis_{a.tag}_tests.csv"), index=False)
    A.to_csv(os.path.join(out, f"analysis_{a.tag}_accuracy.csv"), index=False)
    F.to_csv(os.path.join(out, f"analysis_{a.tag}_macro_f1.csv"), index=False)
    D.to_csv(os.path.join(out, f"analysis_{a.tag}_differences.csv"), index=False)
    json.dump({"args": vars(a), "input_md5_16": {k: md5_16(v) for k, v in files.items() if os.path.exists(v)},
               "numpy": np.__version__, "pandas": pd.__version__, "python": sys.version.split()[0]},
              open(os.path.join(out, f"analysis_{a.tag}_manifest.json"), "w"), indent=2)
    print(f"\n[done] wrote analysis_{a.tag}_*.csv and manifest to {out}")


if __name__ == "__main__":
    main()
