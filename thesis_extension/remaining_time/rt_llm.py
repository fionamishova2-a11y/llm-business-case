#!/usr/bin/env python3
"""LLM remaining-time prediction on the frozen sample. Conditions: base | elapsed | stats | elapsed_stats.
Same prompts for both models, k demonstrations (default 8; --demo-mode fixed|pool|lead|last_lead), optional lead-time line (--lead), temperature 0, strict JSON parsing.
Keys only from environment variables (GEMINI_API_KEY / DEEPSEEK_API_KEY). Cache per backend, atomic writes, one writer per cache.
Usage:  python rt_llm.py --out-dir rt_out --backend deepseek --model deepseek-flash --cond base --dry-run
        python rt_llm.py --out-dir rt_out --backend gemini --model gemini-3.1-flash-lite --cond base --workers 1"""
import argparse, hashlib, json, math, os, time, atexit
import numpy as np, pandas as pd
from rt_common import lead_bucket

HEAD = ("You predict the remaining processing time of a baggage item at Brussels Airport. "
        "Given the activities the item has completed so far, predict how many minutes remain between the last "
        "activity shown and the last recorded activity of the item (0 if the item has no further activity). "
        'Answer with one JSON object only: {"remaining_minutes": <non-negative number>}.')

def fmt_prefix(acts, elapsed, with_elapsed):
    if with_elapsed:
        return " -> ".join(f"{a} (+{e:.1f} min)" for a, e in zip(acts, elapsed))
    return " -> ".join(acts)

def stats_line(stats, last):
    s = stats["by_last"].get(last)
    if not s: return "Statistics from past items: none available for this last activity."
    return (f"Statistics from past items whose last activity was {last}: the remaining time was {s['median']:.1f} minutes at the median "
            f"(25th to 75th percentile: {s['q25']:.1f} to {s['q75']:.1f}; {s['n']} items).")

def lead_line(h):
    h = float(h)
    return (f"The first activity of this item was recorded {h:.1f} hours before its scheduled departure." if h >= 0 else
            f"The first activity of this item was recorded {abs(h):.1f} hours after its scheduled departure.")

def pick(sub, k, seed=42):
    """k pool items spread evenly over the remaining-time quantiles of `sub` (deterministic), then shuffled with a fixed seed"""
    sub = sorted(sub, key=lambda d: (d["remaining_min"], d["case_id"], d["k"]))
    pos = np.unique(np.round((np.arange(k) + 0.5) / k * (len(sub) - 1)).astype(int))
    ch = [sub[i] for i in pos]; np.random.default_rng(seed).shuffle(ch); return ch

def build_prompt(acts, elapsed, cond, demos, stats, lead_h=None):
    we, ws = "elapsed" in cond, "stats" in cond
    wl = lead_h is not None
    parts = [HEAD, ""]
    if we: parts.append("Each activity is followed by the minutes elapsed since the first activity of the item.\n")
    parts.append("Examples:")
    for d in demos:
        if wl: parts.append(lead_line(d["lead_h"]))
        parts.append(f"Activities so far: {fmt_prefix(d['acts'], d['elapsed_min'], we)}")
        if ws: parts.append(stats_line(stats, d["acts"][-1]))
        parts.append(f'Answer: {{"remaining_minutes": {d["remaining_min"]:.1f}}}\n')
    parts.append("Now the item to predict:")
    if wl: parts.append(lead_line(lead_h))
    parts.append(f"Activities so far: {fmt_prefix(acts, elapsed, we)}")
    if ws: parts.append(stats_line(stats, acts[-1]))
    parts.append("Answer:")
    return "\n".join(parts)

def parse(raw):
    try: o = json.loads((raw or "").strip())
    except Exception: return None
    v = o.get("remaining_minutes") if isinstance(o, dict) else None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0: return None
    return float(v)

class Mock:
    def generate(self, prompt, t): return json.dumps({"remaining_minutes": int(hashlib.md5(prompt.encode()).hexdigest(), 16) % 120})

class DeepSeek:
    def __init__(self, model, thinking=False):
        from openai import OpenAI
        self.c = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com"); self.m = model; self.th = thinking
    def generate(self, prompt, t):
        err = None
        for i in range(5):
            try:
                r = self.c.chat.completions.create(model=self.m, messages=[{"role": "user", "content": prompt}], temperature=t,
                        response_format={"type": "json_object"}, extra_body={"thinking": {"type": "enabled" if self.th else "disabled"}})
                return r.choices[0].message.content
            except Exception as e: err = e; time.sleep(2 ** i)
        raise RuntimeError(f"DeepSeek failed: {err}")

class Gemini:
    def __init__(self, model, sleep):
        from google import genai
        from google.genai import types
        self.t = types; self.c = genai.Client(); self.m = model; self.sleep = sleep
    def generate(self, prompt, t):
        from google.genai.errors import APIError
        cfg = self.t.GenerateContentConfig(temperature=t, response_mime_type="application/json",
              response_schema={"type": "object", "properties": {"remaining_minutes": {"type": "number"}}, "required": ["remaining_minutes"]})
        err = None
        for i in range(5):
            try:
                time.sleep(self.sleep)
                return self.c.models.generate_content(model=self.m, contents=prompt, config=cfg).text
            except APIError as e:
                err = e; time.sleep(25 if ("429" in str(e) or "RESOURCE_EXHAUSTED" in str(e)) else 2 ** i)
        raise RuntimeError(f"Gemini failed: {err}")

def save_cache(p, c):
    tmp = f"{p}.tmp{os.getpid()}"; json.dump(c, open(tmp, "w")); os.replace(tmp, p)

def lock(p):
    l = p + ".lock"
    try: fd = os.open(l, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError: raise SystemExit(f"[error] cache in use ({l}); delete it only if no run is active")
    os.write(fd, str(os.getpid()).encode()); os.close(fd); atexit.register(lambda: os.path.exists(l) and os.remove(l))

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", default="rt_out"); ap.add_argument("--backend", choices=["mock", "deepseek", "gemini"], default="mock")
ap.add_argument("--model", default="mock"); ap.add_argument("--cond", choices=["base", "elapsed", "stats", "elapsed_stats"], required=True)
ap.add_argument("--tag", default=None, help="file tag, default <backend>_<cond>"); ap.add_argument("--temperature", type=float, default=0.0)
ap.add_argument("--workers", type=int, default=1); ap.add_argument("--gemini-sleep", type=float, default=4.2)
ap.add_argument("--lead", action="store_true", help="add the lead-time line to the query and to every demonstration (needs --demo-mode other than fixed)")
ap.add_argument("--demo-mode", choices=["fixed", "pool", "lead", "last_lead"], default="fixed",
                help="fixed: rt_demos.json; pool: k quantile-spread train prefixes; lead: same, from the query's lead bucket; last_lead: same lead bucket and last activity (falls back to lead bucket if fewer than 3k)")
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--sample", type=int, default=None, help="first N rows only (tests)"); ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()

S = pd.read_csv(os.path.join(a.out_dir, "rt_sample.csv"), dtype={"sample_id": str})
if a.sample: S = S.head(a.sample)
demos = json.load(open(os.path.join(a.out_dir, "rt_demos.json"))); stats = json.load(open(os.path.join(a.out_dir, "rt_stats.json")))
tag = a.tag or f"{a.backend}_{a.cond}" + ("_lead" if a.lead else "") + ("" if a.demo_mode == "fixed" else f"_{a.demo_mode}{a.k}")
if a.lead and a.demo_mode == "fixed": raise SystemExit("[error] --lead needs demonstrations with a lead time: use --demo-mode pool|lead|last_lead")
pool = None
if a.demo_mode != "fixed":
    pp = os.path.join(a.out_dir, "rt_demo_pool.json")
    if not os.path.exists(pp): raise SystemExit("rt_demo_pool.json missing (run rt_demopool.py first)")
    pool = json.load(open(pp))
    byb = {}
    for d in pool: byb.setdefault(d["lead_bucket"], []).append(d)
    bylb = {}
    for d in pool: bylb.setdefault((d["lead_bucket"], d["last_act"]), []).append(d)
def demos_for(r):
    if a.demo_mode == "fixed": return demos
    if a.demo_mode == "pool": return pick(pool, a.k)
    b = str(lead_bucket(r.lead_h))
    if a.demo_mode == "last_lead" and len(bylb.get((b, r.last_act), [])) >= 3 * a.k: return pick(bylb[(b, r.last_act)], a.k)
    return pick(byb[b], a.k)

items = []
for r in S.itertuples(index=False):
    acts = str(r.prefix).split(" | "); k = int(r.k); assert len(acts) == k, f"prefix/length mismatch for {r.sample_id}"
    # elapsed minutes per step of this prefix come from the log: stored only for the last step, so rebuild from rt_steps if present
    items.append((r.sample_id, acts, r))
steps = {}
sp = os.path.join(a.out_dir, "rt_steps.json")
if "elapsed" in a.cond:
    if not os.path.exists(sp): raise SystemExit("rt_steps.json missing (run rt_baselines.py first)")
    steps = json.load(open(sp))
prompts = []
for sid, acts, r in items:
    el = steps.get(sid, [0.0] * len(acts))
    prompts.append((sid, build_prompt(acts, el, a.cond, demos_for(r), stats, float(r.lead_h) if a.lead else None)))

if a.dry_run:
    p = os.path.join(a.out_dir, f"rt_prompts_{tag}.jsonl")
    with open(p, "w") as f:
        for sid, pr in prompts: f.write(json.dumps({"sample_id": sid, "prompt": pr}) + "\n")
    print(f"[dry-run] {len(prompts)} prompts -> {p}; example:\n{prompts[0][1]}"); raise SystemExit

backend = Mock() if a.backend == "mock" else DeepSeek(a.model) if a.backend == "deepseek" else Gemini(a.model, a.gemini_sleep)
cache_p = os.path.join(a.out_dir, f"rt_cache_{a.backend}_{a.model.replace('/', '_')}.json"); lock(cache_p)
cache = json.load(open(cache_p)) if os.path.exists(cache_p) else {}
key = lambda pr: hashlib.md5(f"{a.backend}|{a.model}|{a.temperature}|{pr}".encode()).hexdigest()
todo = {key(pr): pr for _, pr in prompts if key(pr) not in cache}
print(f"[info] {len(prompts)} prompts, {len(prompts) - len(todo)} cached, {len(todo)} calls, workers={a.workers}", flush=True)
done = 0
if a.workers <= 1:
    for k_, pr in todo.items():
        cache[k_] = backend.generate(pr, a.temperature); done += 1
        if done % 25 == 0: save_cache(cache_p, cache); print(f"  calls {done}/{len(todo)}", flush=True)
else:
    from concurrent.futures import ThreadPoolExecutor, as_completed
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(backend.generate, pr, a.temperature): k_ for k_, pr in todo.items()}
        for fu in as_completed(futs):
            cache[futs[fu]] = fu.result(); done += 1
            if done % 25 == 0: save_cache(cache_p, cache); print(f"  calls {done}/{len(todo)}", flush=True)
save_cache(cache_p, cache)
rows = []
for (sid, pr) in prompts:
    raw = cache[key(pr)]; v = parse(raw)
    rows.append(dict(sample_id=sid, raw=raw, pred_min=np.nan if v is None else v, invalid=v is None))
out = pd.DataFrame(rows); path = os.path.join(a.out_dir, f"rt_pred_{tag}.csv"); out.to_csv(path, index=False)
print(f"[info] wrote {path}: {len(out)} rows, {int(out.invalid.sum())} invalid")
