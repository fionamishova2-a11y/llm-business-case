"""
llm_predictor_patched.py
========================
Patched version of llm_predictor.py for traceability. What changed, and why:

  1. parse_response: STRICT by default (exact label match, as the thesis states).
     --parse-mode lenient reproduces the old behaviour (case-insensitive and
     substring matching) so earlier results can be regenerated and compared.
  2. Cache: file and key now include the MODEL NAME, so two models on the same
     backend can never read each other's answers.
  3. Fail loudly instead of silently changing the design:
       - --inject-context without a lead_hours column (or with missing values) aborts
       - --sample > 0 without llm_sample_ids.csv aborts (no fallback sampler)
  4. Lead-time wording: default "first-scan" says the number is measured at the
     case's first event. --context-wording legacy reproduces the old sentence
     ("is scheduled to depart in X hours").
  5. Demonstrations: --demo-mode sample reproduces the old rng.sample draw;
     --demo-mode nested shuffles the pool once, then takes the first k, so the
     k=2 set is inside k=4, inside k=8, ... (needed for the k-sweep).
     The demonstrations actually used are written to fewshots_used*.json.
  6. --dry-run builds every prompt, writes prompts*.jsonl, and stops before any
     API call (free: gives the full prompt of every instance for the appendix).
  7. Every output row carries model, prompt_md5 and parse_mode; a run manifest
     (run_manifest*.json) records arguments, model, rules-file hash, versions, time.
  8. [EOS] is always accepted as a valid label when parsing, even if it is not
     listed in activities.json (the prompt itself is built exactly as before).

Smoke test (no API key):
    python llm_predictor_patched.py --out-dir lstm_out --backend mock --sample 50
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import re
import sys
import time
from typing import Callable, Dict, List

import pandas as pd


# --------------------------------------------------------------------------- #
# Prompt encoders                                                             #
# --------------------------------------------------------------------------- #
def encode_sequence(prefix: List[str]) -> str:
    return "Activities so far: " + " -> ".join(prefix)


def encode_table(prefix: List[str]) -> str:
    rows = "\n".join(f"{i+1}\t{a}" for i, a in enumerate(prefix))
    return "Step\tActivity\n" + rows


def encode_narrative(prefix: List[str]) -> str:
    if len(prefix) == 1:
        return f"A baggage item has so far completed one step: {prefix[0]}."
    body = ", then ".join(prefix)
    return f"A baggage item has so far gone through these steps in order: {body}."


ENCODERS: Dict[str, Callable[[List[str]], str]] = {
    "sequence": encode_sequence,
    "table": encode_table,
    "narrative": encode_narrative,
}


# --------------------------------------------------------------------------- #
# Prompt assembly (unchanged from the original)                               #
# --------------------------------------------------------------------------- #
def build_prompt(prefix: List[str], encoder, allowed: List[str], eos: str,
                 fewshots: List[dict], domain_rules: str = "",
                 case_context: str = "",
                 rules_heading: str = "Domain routing rules you must take into account:") -> str:
    lines = []
    lines.append(
        "You are predicting the NEXT activity of a baggage-handling process at an "
        "airport, given the activities observed so far."
    )
    lines.append(
        "Choose exactly ONE activity from this allowed list and nothing else:\n"
        + ", ".join(allowed)
    )
    lines.append(
        f'If you believe the process has finished, answer "{eos}" '
        "(it means the case ends here)."
    )
    if domain_rules:
        lines.append(rules_heading + "\n" + domain_rules)
    if fewshots:
        ex = []
        for s in fewshots:
            ex.append(encoder(s["prefix"]) + f'\nNext activity: {s["next"]}')
        lines.append("Examples:\n\n" + "\n\n".join(ex))
    lines.append("Now predict for this case:")
    if case_context:
        lines.append(case_context)
    lines.append(encoder(prefix))
    lines.append('Respond ONLY with JSON: {"next_activity": "<one activity>"}')
    return "\n\n".join(lines)


def select_demos(pool: List[dict], mode: str, k: int, seed: int) -> List[dict]:
    """Choose k demonstrations from the pool.
      sample   : legacy random.sample (independent draw for every k)
      nested   : shuffle the pool once, take the first k (nested across k, but the first
                 k can be unbalanced in prefix length)
      balanced : nested AND balanced: group the pool by prefix length, shuffle inside each
                 group and the order of the groups once (seed), then take one example per
                 group in turn. Every k-prefix of the order spreads over the prefix lengths,
                 and sets for smaller k are contained in sets for larger k."""
    if mode == "sample":
        return random.Random(seed).sample(pool, min(k, len(pool)))
    if mode == "nested":
        order = list(pool)
        random.Random(seed).shuffle(order)
        return order[:k]
    rng = random.Random(seed)
    groups = {}
    for ex in pool:
        groups.setdefault(len(ex["prefix"]), []).append(ex)
    lengths = sorted(groups)
    rng.shuffle(lengths)                       # fixed, seeded order in which lengths are visited
    for L_ in lengths:
        rng.shuffle(groups[L_])
    order = []
    while any(groups[L_] for L_ in lengths):
        for L_ in lengths:
            if groups[L_]:
                order.append(groups[L_].pop(0))
    return order[:k]


def context_line(lead_hours: float, wording: str) -> str:
    """Time-to-departure context line. `lead_hours` is measured at the case's FIRST event."""
    if wording == "legacy":
        return ("Additional context: this bag is scheduled to "
                f"depart in {float(lead_hours):.1f} hours.")
    lead = float(lead_hours)
    if lead >= 0:
        return ("Additional context: this bag's first scan was "
                f"{lead:.1f} hours before its scheduled departure.")
    return ("Additional context: this bag's first scan was "
            f"{abs(lead):.1f} hours after its scheduled departure.")


# --------------------------------------------------------------------------- #
# Backends (unchanged apart from being listed here)                           #
# --------------------------------------------------------------------------- #
class MockBackend:
    """Deterministic fake LLM for pipeline testing (no network)."""
    def __init__(self, allowed: List[str]):
        self.allowed = allowed

    def generate(self, prompt: str, temperature: float) -> str:
        h = int(hashlib.md5(prompt.encode()).hexdigest(), 16)
        return json.dumps({"next_activity": self.allowed[h % len(self.allowed)]})


class DeepSeekBackend:
    """DeepSeek via its OpenAI-compatible endpoint. Reads DEEPSEEK_API_KEY."""
    def __init__(self, model: str = "deepseek-chat", thinking: bool = False):
        from openai import OpenAI
        self.thinking = thinking
        self.client = OpenAI(
            api_key=os.environ["DEEPSEEK_API_KEY"],
            base_url="https://api.deepseek.com",
        )
        self.model = model

    def generate(self, prompt: str, temperature: float) -> str:
        last_err = None
        for attempt in range(5):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=temperature,
                    response_format={"type": "json_object"},
                    extra_body={"thinking": {"type": "enabled" if self.thinking else "disabled"}},
                )
                return resp.choices[0].message.content
            except Exception as e:
                last_err = e
                time.sleep(2 ** attempt)
        raise RuntimeError(f"DeepSeek call failed after retries: {last_err}")


class AnthropicBackend:
    """Claude via the Anthropic Messages API. Reads ANTHROPIC_API_KEY."""

    SYSTEM = ("You are a next-activity predictor. Respond with a single JSON "
              "object and nothing else, in the form "
              '{"next_activity": "<one activity>"}. '
              "Do not add explanation, reasoning, or markdown fences.")

    def __init__(self, model: str = "claude-sonnet-5"):
        import anthropic
        self.client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        self.model = model

    def generate(self, prompt: str, temperature: float) -> str:
        last_err = None
        for attempt in range(5):
            try:
                resp = self.client.messages.create(
                    model=self.model,
                    max_tokens=64,
                    temperature=temperature,
                    system=self.SYSTEM,
                    messages=[
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": "{"},
                    ],
                    timeout=90,
                )
                text = "".join(b.text for b in resp.content if b.type == "text")
                return "{" + text
            except Exception as e:
                last_err = e
                time.sleep(2 ** attempt)
        raise RuntimeError(f"Anthropic call failed after retries: {last_err}")


class GeminiBackend:
    """Gemini via the unified google-genai SDK."""
    def __init__(self, model: str):
        from google import genai
        from google.genai import types
        self._types = types
        self.client = genai.Client()          # reads GEMINI_API_KEY / GOOGLE_API_KEY
        self.model = model

    def generate(self, prompt: str, temperature: float) -> str:
        from google.genai.errors import APIError
        cfg = self._types.GenerateContentConfig(
            temperature=temperature,
            response_mime_type="application/json",
            response_schema={
                "type": "object",
                "properties": {"next_activity": {"type": "string"}},
                "required": ["next_activity"],
            },
        )
        last_err = None
        for attempt in range(5):
            try:
                time.sleep(4.2)   # free tier: 15 RPM
                resp = self.client.models.generate_content(
                    model=self.model, contents=prompt, config=cfg)
                return resp.text
            except APIError as e:
                last_err = e
                msg = str(e)
                wait = 25 if ('429' in msg or 'RESOURCE_EXHAUSTED' in msg) else 2 ** attempt
                time.sleep(wait)
        raise RuntimeError(f"Gemini call failed after retries: {last_err}")


# --------------------------------------------------------------------------- #
# Response parsing / validation                                               #
# --------------------------------------------------------------------------- #
def parse_response(raw: str, valid: List[str], mode: str = "strict") -> str:
    """Map a raw model answer to a label, or '__INVALID__'.

    strict  : the JSON must parse, contain a string field next_activity, and the
              string must equal one of the valid labels exactly.
    lenient : the previous behaviour (case-insensitive match, then substring match).
    """
    text = (raw or "").strip()
    if mode == "strict":
        try:
            obj = json.loads(text)
        except Exception:
            return "__INVALID__"
        pred = obj.get("next_activity") if isinstance(obj, dict) else None
        return pred if isinstance(pred, str) and pred in valid else "__INVALID__"

    # lenient (legacy)
    lower = {a.lower(): a for a in valid}
    try:
        obj = json.loads(text)
        pred = str(obj.get("next_activity", "")).strip()
    except Exception:
        pred = text.strip().strip('"').strip()
    if pred in valid:
        return pred
    if pred.lower() in lower:
        return lower[pred.lower()]
    for a in valid:
        if a.lower() in pred.lower():
            return a
    return "__INVALID__"


# --------------------------------------------------------------------------- #
# Caching                                                                     #
# --------------------------------------------------------------------------- #
BUCKET_TEXT = {
    "after_dep": "after the scheduled departure",
    "tight": "0 to 1 hours before the scheduled departure",
    "normal": "1 to 3 hours before the scheduled departure",
    "early": "3 to 6 hours before the scheduled departure",
    "very_early": "more than 6 hours before the scheduled departure",
}


def lead_bucket(h: float) -> str:
    """right-closed lead-time buckets: <=0 | (0,1] | (1,3] | (3,6] | >6 hours"""
    if h <= 0: return "after_dep"
    if h <= 1: return "tight"
    if h <= 3: return "normal"
    if h <= 6: return "early"
    return "very_early"


SWAP_INFO = {"last": None}   # (old top, new top) of the last local_block call when --local-swap-top is used


def local_block(stats: dict, mode: str, last: str, hours, top: int, min_n: int, loc=None, flight=None, swap=False) -> str:
    """Statistics (from the training split) for the prefix's last activity, as plain text.
    mode 'last'        : all bags
    mode 'last_bucket' : bags in the same lead-time bucket (falls back to all bags if fewer than min_n)"""
    SWAP_INFO["last"] = None
    counts, scope = stats["last"].get(last), "all bags"
    if mode == "last_loc":
        c = (stats.get("last_loc") or {}).get(last, {}).get(str(loc))
        if c and sum(c.values()) >= min_n:
            counts, scope = c, f"bags at location {loc}"
        else:
            scope = "all bags (too few bags at this location)"
    if mode in ("last_airport", "last_airline"):
        what = "airport code" if mode == "last_airport" else "airline"
        c = (stats.get(mode) or {}).get(last, {}).get(str(flight))
        if c and sum(c.values()) >= min_n:
            counts, scope = c, f"bags on flights with {what} {flight}"
        else:
            scope = f"all bags (too few bags with this {what})"
    if mode == "last_bucket":
        b = lead_bucket(float(hours))
        c = stats["last_bucket"].get(b, {}).get(last)
        if c and sum(c.values()) >= min_n:
            counts, scope = c, f"bags whose first scan was {BUCKET_TEXT[b]}"
        else:
            scope = "all bags (too few bags in this lead-time group)"
    if not counts:
        return f'After "{last}" there are no statistics in the training data.'
    tot = sum(counts.values())
    items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    if swap and len(items) >= 2:       # counterfactual: the two most common activities exchange their names, the numbers stay
        (a0, n0), (a1, n1) = items[0], items[1]
        SWAP_INFO["last"] = (a0, a1)
        items = [(a1, n0), (a0, n1)] + items[2:]
    shown, rest = items[:top], items[top:]
    parts = [f"{a}: {100.0 * n / tot:.1f}%" for a, n in shown]
    if rest:
        parts.append(f"other ({len(rest)} activities): {100.0 * sum(n for _, n in rest) / tot:.1f}%")
    return (f'After "{last}", for {scope} (n = {tot:,} in the training data), the next activity was:\n'
            + "\n".join(parts))


def load_cache(path: str) -> dict:
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def save_cache(path: str, cache: dict) -> None:
    with open(path, "w") as f:
        json.dump(cache, f, ensure_ascii=False)


def safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)


def file_sha(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


# --------------------------------------------------------------------------- #
# Main                                                                        #
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="lstm_out")
    ap.add_argument("--backend", choices=["gemini", "mock", "deepseek", "anthropic"], default="mock")
    ap.add_argument("--model", default="gemini-2.5-pro",
                    help="exact model identifier; it is part of the cache key and the output")
    ap.add_argument("--encoding", choices=list(ENCODERS), default="sequence")
    ap.add_argument("--shots", type=int, default=8)
    ap.add_argument("--demo-mode", choices=["sample", "nested", "balanced"], default="sample",
                    help="sample = legacy random.sample; nested = shuffle once, take first k; "
                         "balanced = nested and spread over prefix lengths (recommended for the k-sweep and main runs)")
    ap.add_argument("--sample", type=int, default=0, help="0 = use all test prefixes")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--runs", type=int, default=1, help=">1 for variance at temp>0")
    ap.add_argument("--rules-heading", default="Domain routing rules you must take into account:",
                    help="heading line above the rules block (default = original wording)")
    ap.add_argument("--rules-file", default=None,
                    help="text file of domain rules (Control or Inject block)")
    ap.add_argument("--inject-context", action="store_true",
                    help="add each case's lead time as a context line")
    ap.add_argument("--context-wording", choices=["first-scan", "legacy"], default="first-scan")
    ap.add_argument("--parse-mode", choices=["strict", "lenient"], default="strict")
    ap.add_argument("--dry-run", action="store_true",
                    help="build all prompts, write prompts*.jsonl, make no API call")
    ap.add_argument("--retrieval", action="store_true",
                    help="use retrieval-based demonstrations instead of fixed few-shots")
    ap.add_argument("--retrieval-metric", default="editsim", choices=["editsim", "suffix", "jaccard"])
    ap.add_argument("--retrieval-k", type=int, default=8)
    ap.add_argument("--retrieval-log", default="lstm_out/cleaned_log.csv")
    ap.add_argument("--workers", type=int, default=1,
                    help="number of API calls in flight at once (1 = sequential). Answers, cache and "
                         "row order do not depend on this value.")
    ap.add_argument("--deepseek-thinking", choices=["off", "on"], default="off",
                    help="DeepSeek only: 'off' sends thinking={'type':'disabled'} (temperature is honoured); "
                         "'on' is the API default (temperature is ignored). Recorded in the manifest.")
    ap.add_argument("--local-stats", default=None,
                    help="JSON from build_local_stats.py; adds per-prompt transition statistics (training split)")
    ap.add_argument("--local-mode", choices=["last", "last_bucket", "last_loc", "last_airport", "last_airline"], default="last")
    ap.add_argument("--local-flight", default=None, help="CSV case_id,dep_airline,dep_airport (build_flight_stats.py --sample-out); needed for last_airport / last_airline")
    ap.add_argument("--local-locations", default=None,
                    help="CSV from build_local_stats.py --sample-ids (sample_id,last_activity,last_location); needed for --local-mode last_loc")
    ap.add_argument("--local-swap-top", action="store_true",
                    help="counterfactual test: exchange the names of the two most common next activities in the statistics block (use a new --tag)")
    ap.add_argument("--local-top", type=int, default=8)
    ap.add_argument("--local-min-n", type=int, default=20)
    ap.add_argument("--local-heading", default="Historical statistics from the training data (1-15 February):")
    ap.add_argument("--expect-pool-size", type=int, default=0,
                    help="with --retrieval: abort unless the training pool has exactly this many "
                         "prefixes (1,197,078 for the 1-15 Feb split)")
    ap.add_argument("--flight-context", default=None,
                    help="CSV with columns case_id,flight_line; the line is appended to the case context")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="", help="suffix for output files")
    args = ap.parse_args()

    suffix = f"_{args.tag}" if args.tag else ""

    # ---- inputs --------------------------------------------------------------
    test = pd.read_csv(os.path.join(args.out_dir, "test_predictions.csv"))
    with open(os.path.join(args.out_dir, "activities.json")) as f:
        meta = json.load(f)
    allowed, eos = meta["activities"], meta["eos_token"]
    valid = allowed if eos in allowed else allowed + [eos]
    print(f"[info] {len(allowed)} labels in the prompt list; "
          f"eos listed in activities.json: {eos in allowed}; valid labels for parsing: {len(valid)}")

    fewshots_all = []
    pool_path = os.path.join(args.out_dir, "fewshot_pool.jsonl")
    if os.path.exists(pool_path):
        with open(pool_path) as f:
            fewshots_all = [json.loads(l) for l in f]

    domain_rules = ""
    rules_hash = None
    if args.rules_file:
        if not os.path.exists(args.rules_file):
            raise SystemExit(f"[error] rules file not found: {args.rules_file}")
        domain_rules = open(args.rules_file).read().strip()
        rules_hash = file_sha(args.rules_file)
    local_stats, local_hash = None, None
    if args.local_stats:
        if args.rules_file:
            raise SystemExit("[error] use either --rules-file or --local-stats, not both")
        local_stats = json.load(open(args.local_stats))
        local_hash = file_sha(args.local_stats)

    # ---- demonstrations ------------------------------------------------------
    fewshots = select_demos(fewshots_all, args.demo_mode, args.shots, args.seed)
    with open(os.path.join(args.out_dir, f"fewshots_used{suffix}.json"), "w") as f:
        json.dump(fewshots, f, indent=2, ensure_ascii=False)
    print(f"[info] demonstrations: {len(fewshots)} (mode={args.demo_mode}, seed={args.seed})")
    encoder = ENCODERS[args.encoding]

    # ---- frozen sample (no fallback sampler) ---------------------------------
    if args.sample > 0:
        sample_path = os.path.join(args.out_dir, "llm_sample_ids.csv")
        if not os.path.exists(sample_path):
            raise SystemExit(f"[error] frozen sample file missing: {sample_path}")
        ids = pd.read_csv(sample_path)["sample_id"]
        test = test.set_index("sample_id").loc[ids].reset_index()
        print(f"[info] frozen sample: {len(test)} ids from {sample_path}")

    # ---- context guard -------------------------------------------------------
    if args.inject_context:
        if "lead_hours" not in test.columns:
            raise SystemExit("[error] --inject-context needs a lead_hours column "
                             "(run augment_leadtime.py first); refusing to run without it")
        n_missing = int(test["lead_hours"].isna().sum())
        if n_missing:
            raise SystemExit(f"[error] {n_missing} instances have no lead_hours")
        print("[info] context example: " + context_line(test["lead_hours"].iloc[0], args.context_wording))

    flight_of = {}
    if args.flight_context:
        fc = pd.read_csv(args.flight_context, dtype=str)
        flight_of = dict(zip(fc["case_id"], fc["flight_line"]))
        miss = [x for x in test["sample_id"].astype(str) if x.rsplit("#", 1)[0] not in flight_of]
        if miss:
            raise SystemExit(f"[error] {len(miss)} instances have no flight line, e.g. {miss[0]}")
        print("[info] flight context example: " + flight_of[str(test["sample_id"].iloc[0]).rsplit("#", 1)[0]])
    loc_of = {}
    if local_stats is not None and args.local_mode == "last_loc":
        if not args.local_locations: raise SystemExit("[error] --local-mode last_loc needs --local-locations")
        if not local_stats.get("last_loc"): raise SystemExit("[error] stats file has no last_loc table (log had no location column)")
        _lt = pd.read_csv(args.local_locations, dtype=str)
        loc_of = {r_.sample_id: (r_.last_activity, r_.last_location) for r_ in _lt.itertuples()}
        _miss = [i for i in test["sample_id"].astype(str) if i not in loc_of]
        if _miss: raise SystemExit(f"[error] {len(_miss)} sample ids without a location, e.g. {_miss[:3]}")
        print(f"[info] last-location file: {len(loc_of)} ids ({file_sha(args.local_locations)})")
    if local_stats is not None and args.local_mode == "last_bucket":
        if "lead_hours" not in test.columns or test["lead_hours"].isna().any():
            raise SystemExit("[error] --local-mode last_bucket needs lead_hours for every instance")
        if "lead_bucket" in test.columns:                      # the bucket rule must match the data's own column
            mism = int((test["lead_hours"].map(lead_bucket) != test["lead_bucket"].astype(str)).sum())
            if mism:
                raise SystemExit(f"[error] {mism} instances: lead_bucket column disagrees with the bucket rule")

    flight_attr = {}
    if local_stats is not None and args.local_mode in ("last_airport", "last_airline"):
        if not args.local_flight: raise SystemExit("[error] --local-mode " + args.local_mode + " needs --local-flight")
        if not local_stats.get(args.local_mode): raise SystemExit("[error] stats file has no " + args.local_mode + " table")
        _fa = pd.read_csv(args.local_flight, dtype=str)
        _col = "dep_airport" if args.local_mode == "last_airport" else "dep_airline"
        flight_attr = dict(zip(_fa["case_id"], _fa[_col]))
        _miss = [i for i in test["sample_id"].astype(str) if i.rsplit("#", 1)[0] not in flight_attr]
        if _miss: raise SystemExit(f"[error] {len(_miss)} sample ids without flight attributes, e.g. {_miss[:3]}")
        print(f"[info] flight attributes: {len(flight_attr)} cases ({file_sha(args.local_flight)})")

    # ---- retrieval (optional, lazy import) ----------------------------------
    retriever = None
    retrieval_info = {}
    retrieved_log = []
    if args.retrieval:
        from retrieval_demos import build_pool, DemonstrationRetriever
        _log = pd.read_csv(args.retrieval_log)
        _log["time:timestamp"] = pd.to_datetime(_log["time:timestamp"])
        _first = _log.groupby("case:concept:name")["time:timestamp"].first()
        _train_ids = set(_first[(_first.dt.month == 2) & (_first.dt.day >= 1) &
                                (_first.dt.day <= 15)].index)
        _train_events = _log[_log["case:concept:name"].isin(_train_ids)]
        pool = build_pool(_train_events, eos_token=eos)
        print(f"[retrieval] training cases: {len(_train_ids):,}; pool prefixes: {len(pool):,}")
        if args.expect_pool_size and len(pool) != args.expect_pool_size:
            raise SystemExit(f"[error] pool has {len(pool):,} prefixes, expected {args.expect_pool_size:,}; "
                             "the cleaned log does not match the LSTM training split")
        retriever = DemonstrationRetriever(pool, block_on_last=True)
        retrieval_info = {"train_cases": len(_train_ids), "pool_prefixes": len(pool),
                          "pool_unique_pairs": len(retriever.pool)}
        print(f"[retrieval] unique (prefix, next) pairs: {len(retriever.pool):,}, "
              f"metric {args.retrieval_metric}, k {args.retrieval_k}")
        del _log, _train_events

    # ---- backend / cache -----------------------------------------------------
    backend = None
    cache, cache_path = {}, None
    if not args.dry_run:
        if args.backend == "mock":
            backend = MockBackend(allowed)
        elif args.backend == "deepseek":
            backend = DeepSeekBackend(args.model, args.deepseek_thinking == "on")
        elif args.backend == "anthropic":
            backend = AnthropicBackend(args.model)
        else:
            backend = GeminiBackend(args.model)
        cache_path = os.path.join(args.out_dir, f"llm_cache_{args.backend}_{safe(args.model)}.json")
        cache = load_cache(cache_path)

    # ---- manifest ------------------------------------------------------------
    manifest = {
        "script": "llm_predictor_patched.py",
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "args": vars(args),
        "rules_file_sha256_16": rules_hash,
        "local_stats_sha256_16": local_hash,
        "local_mode": args.local_mode if local_stats is not None else None,
        "local_locations_sha256_16": file_sha(args.local_locations) if args.local_locations else None,
        "n_instances": int(len(test)),
        "valid_labels": len(valid),
        "retrieval": retrieval_info or None,
        "python": sys.version.split()[0],
        "pandas": pd.__version__,
        "platform": platform.platform(),
    }
    with open(os.path.join(args.out_dir, f"run_manifest{suffix}.json"), "w") as f:
        json.dump(manifest, f, indent=2, default=str)

    # ---- main loop -----------------------------------------------------------
    rows, prompts_out, items, swap_log = [], [], [], []
    for run in range(args.runs):
        for i, r in enumerate(test.itertuples(index=False)):
            prefix = str(r.prefix).split(" | ")
            case_context = ""
            if args.inject_context:
                case_context = context_line(getattr(r, "lead_hours"), args.context_wording)
            if flight_of:
                fl = flight_of[str(r.sample_id).rsplit("#", 1)[0]]
                case_context = (case_context + " " + fl).strip()
            if retriever is not None:
                retrieved = retriever.retrieve(prefix, k=args.retrieval_k, metric=args.retrieval_metric)
                dynamic_shots = [{"prefix": list(p), "next": n} for p, n in retrieved]
                retrieved_log.append({"sample_id": str(r.sample_id), "demos": dynamic_shots})
            else:
                dynamic_shots = fewshots

            rules_i, heading_i = domain_rules, args.rules_heading
            if local_stats is not None:
                loc_i = None
                if args.local_mode == "last_loc":
                    act_chk, loc_i = loc_of[str(r.sample_id)]
                    if act_chk != prefix[-1]:
                        raise SystemExit(f"[error] {r.sample_id}: last activity {prefix[-1]!r} differs from the log's {act_chk!r}")
                rules_i = local_block(local_stats, args.local_mode, prefix[-1],
                                      getattr(r, "lead_hours", None), args.local_top, args.local_min_n, loc_i,
                                      flight_attr.get(str(r.sample_id).rsplit("#", 1)[0]), swap=args.local_swap_top)
                if args.local_swap_top:
                    sw = SWAP_INFO["last"]
                    swap_log.append({"sample_id": str(r.sample_id), "old_top": sw[0] if sw else "", "new_top": sw[1] if sw else ""})
                heading_i = args.local_heading
            prompt = build_prompt(prefix, encoder, allowed, eos, dynamic_shots,
                                  rules_i, case_context, heading_i)
            pmd5 = hashlib.md5(prompt.encode()).hexdigest()

            if args.dry_run:
                prompts_out.append({"sample_id": str(r.sample_id), "run": run,
                                    "prompt_md5": pmd5, "prompt": prompt})
                continue

            _extra = f"|think={args.deepseek_thinking}" if args.backend == "deepseek" else ""
            key = hashlib.md5(
                f"{args.backend}|{args.model}|{run}|{args.temperature}{_extra}|{prompt}".encode()
            ).hexdigest()
            items.append({"sample_id": r.sample_id, "run": run, "pmd5": pmd5,
                          "key": key, "prompt": prompt})

    if not args.dry_run:
        # ---- phase 2: call the API for every prompt not already in the cache ----
        todo = {}
        for it in items:
            if it["key"] not in cache and it["key"] not in todo:
                todo[it["key"]] = it["prompt"]
        n_cached = sum(1 for it in items if it["key"] in cache)
        print(f"[info] {len(items)} prompts: {n_cached} already cached, "
              f"{len(todo)} unique calls to make, workers={args.workers}", flush=True)
        done = 0
        if args.workers <= 1:
            for key, prompt in todo.items():
                cache[key] = backend.generate(prompt, args.temperature)
                done += 1
                if done % 25 == 0:
                    save_cache(cache_path, cache)
                if done % 50 == 0:
                    print(f"  calls: {done}/{len(todo)}", flush=True)
        else:
            from concurrent.futures import ThreadPoolExecutor, as_completed
            ex = ThreadPoolExecutor(max_workers=args.workers)
            futs = {ex.submit(backend.generate, prompt, args.temperature): key
                    for key, prompt in todo.items()}
            try:
                for fu in as_completed(futs):
                    cache[futs[fu]] = fu.result()
                    done += 1
                    if done % 25 == 0:
                        save_cache(cache_path, cache)
                    if done % 50 == 0:
                        print(f"  calls: {done}/{len(todo)}", flush=True)
            except BaseException:
                for fu in futs:
                    fu.cancel()
                ex.shutdown(wait=True, cancel_futures=True)
                for fu in futs:                      # keep every call that did finish
                    if fu.done() and not fu.cancelled() and fu.exception() is None:
                        cache[futs[fu]] = fu.result()
                save_cache(cache_path, cache)
                raise
            ex.shutdown(wait=True)
        save_cache(cache_path, cache)

        # ---- phase 3: assemble the rows in the original order ----
        for it in items:
            raw = cache[it["key"]]
            rows.append({
                "sample_id": it["sample_id"], "run": it["run"], "encoding": args.encoding,
                "llm_pred_label": parse_response(raw, valid, args.parse_mode), "raw": raw,
                "model": args.model, "prompt_md5": it["pmd5"], "parse_mode": args.parse_mode,
            })

    if retrieved_log:
        rpath = os.path.join(args.out_dir, f"retrieved_demos{suffix}.jsonl")
        with open(rpath, "w") as f:
            for e in retrieved_log:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        print(f"[info] wrote the retrieved demonstrations of each instance -> {rpath}")
    if swap_log:
        pd.DataFrame(swap_log).drop_duplicates("sample_id").to_csv(os.path.join(args.out_dir, f"swap_log{suffix}.csv"), index=False)
        print(f"[info] wrote swap_log{suffix}.csv (the swapped pairs; no data of the log)")
    if args.dry_run:
        path = os.path.join(args.out_dir, f"prompts{suffix}.jsonl")
        with open(path, "w") as f:
            for p in prompts_out:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        print(f"[dry-run] wrote {len(prompts_out)} prompts -> {path} (no API call made)")
        return

    save_cache(cache_path, cache)
    out = pd.DataFrame(rows)
    out_path = os.path.join(args.out_dir, f"llm_predictions{suffix}.csv")
    out.to_csv(out_path, index=False)
    n_invalid = int((out.llm_pred_label == "__INVALID__").sum())
    print(f"[info] wrote {out_path} ({len(out)} rows, {n_invalid} invalid, parse_mode={args.parse_mode})")


if __name__ == "__main__":
    main()
