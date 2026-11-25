"""
retrieval_demos.py
Retrieval-based few-shot demonstration selection for the conversational
next-activity-prediction (NAP) ablation.

Purpose (RQ1 follow-up)
-----------------------
The `base` condition uses a fixed set of few-shot demonstrations. This module
selects, for each query prefix, the k TRAINING prefixes most similar to it under
a control-flow similarity metric. Comparing a `retrieval` condition against the
fixed `base` condition disentangles two explanations for the LLM losing to the
first-order Markov lookup:
    (a) in-context learning itself is not the lever for this task, or
    (b) the fixed demonstrations were simply unrepresentative.

Design choices
--------------
- Demonstrations are drawn ONLY from the training split. Because the split is
  case-level and chronological, no test case can appear in the pool -> no leakage.
- Labels are equipment codes with little natural-language semantics, so we use
  CONTROL-FLOW similarity over activity sequences, not text embeddings.
- Retrieval is blocked by the last activity of the prefix: next-activity
  prediction is dominated by recent context, so blocking both speeds up search
  and matches the task structure. Set block_on_last=False to scan the full pool.
- Two metrics are provided so you can test whether ORDER matters:
    * "editsim"  : 1 - normalized Levenshtein over the full activity sequence.
    * "suffix"   : longest common suffix length. This is the Markov-parallel
                   retriever -- retrieving by suffix is essentially handing the
                   model its Markov neighbours, which is exactly the RQ1 probe.
    * "jaccard"  : order-free set overlap (baseline).

The retriever is deliberately separate from prompt formatting: it only decides
WHICH demonstrations to use. Keep your existing prompt-building function and feed
it the returned (prefix, next_activity) pairs.
"""

from __future__ import annotations
import pandas as pd
from collections import defaultdict


# ---------- similarity metrics over activity sequences ----------

def _lcs_suffix(a, b):
    """Length of the longest common suffix of two activity sequences."""
    n = 0
    for x, y in zip(reversed(a), reversed(b)):
        if x == y:
            n += 1
        else:
            break
    return n


def _norm_edit_sim(a, b):
    """1 - (levenshtein / max(len)). Order-sensitive control-flow similarity."""
    la, lb = len(a), len(b)
    if la == 0 and lb == 0:
        return 1.0
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        ai = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ai == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return 1.0 - prev[lb] / max(la, lb)


def _jaccard(a, b):
    """Order-free set overlap over activities (baseline metric)."""
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


_METRICS = {
    "editsim": _norm_edit_sim,
    "suffix": _lcs_suffix,
    "jaccard": _jaccard,
}


# ---------- demonstration pool ----------

def build_pool(train_events: pd.DataFrame,
               case_col="case:concept:name",
               act_col="concept:name",
               ts_col="time:timestamp",
               eos_token="[EOS]",
               min_prefix_len=1):
    """
    Build (prefix, next_activity) demonstrations from TRAIN events only.

    Mirrors the LSTM instance generation (1 <= k <= n): for a trace [a1..an],
    emit prefixes a1..ak -> a_{k+1} for k in [1, n-1], and a1..an -> EOS.

    Pass in ONLY the training-split events (filter the cleaned log to your train
    case ids before calling this) so the pool matches your baseline exactly.
    """
    df = train_events.sort_values([case_col, ts_col])
    pool = []
    for _, g in df.groupby(case_col, sort=False):
        seq = g[act_col].tolist()
        n = len(seq)
        for k in range(1, n + 1):
            if k < min_prefix_len:
                continue
            prefix = tuple(seq[:k])
            target = seq[k] if k < n else eos_token
            pool.append((prefix, target))
    return pool


class DemonstrationRetriever:
    def __init__(self, pool, block_on_last=True):
        """pool: list of (prefix_tuple, next_activity) from the TRAIN split."""
        # Collapse identical (prefix, next) pairs once, keeping the FIRST occurrence and its order.
        # retrieve() already skipped later duplicates, so results are unchanged; this only
        # removes repeated scoring work (many baggage traces are identical).
        self.n_raw = len(pool)
        pool = list(dict.fromkeys(pool))
        self.pool = pool
        self.block_on_last = block_on_last
        self._by_last = defaultdict(list)
        if block_on_last:
            for idx, (pref, _) in enumerate(pool):
                key = pref[-1] if pref else "<START>"
                self._by_last[key].append(idx)

    def _candidate_indices(self, prefix):
        if self.block_on_last:
            key = prefix[-1] if prefix else "<START>"
            cand = self._by_last.get(key)
            if cand:
                return cand
            # last activity unseen in train -> fall back to full pool
        return range(len(self.pool))

    def retrieve(self, prefix, k=8, metric="editsim", dedup=True):
        """
        Return the top-k (prefix, next_activity) demonstrations for `prefix`,
        most similar first. `dedup` collapses identical (prefix, target) pairs
        so you don't waste shots on duplicates.
        """
        prefix = tuple(prefix)
        score_fn = _METRICS[metric]
        scored, seen = [], set()
        for idx in self._candidate_indices(prefix):
            pref, nxt = self.pool[idx]
            if dedup:
                sig = (pref, nxt)
                if sig in seen:
                    continue
                seen.add(sig)
            s = score_fn(prefix, pref)
            # tie-breakers: longer common suffix, then closer length
            tb = _lcs_suffix(prefix, pref)
            scored.append((s, tb, -abs(len(pref) - len(prefix)), idx))
        scored.sort(reverse=True)
        return [self.pool[i[3]] for i in scored[:k]]


# ---------- synthetic self-test (verification-first, no real data needed) ----------

if __name__ == "__main__":
    events = pd.DataFrame({
        "case:concept:name": ["a", "a", "a", "a", "b", "b", "b", "b"],
        "concept:name":      ["X1", "X2", "X3", "X4", "Y1", "Y2", "X3", "Z4"],
        "time:timestamp":    pd.to_datetime([
            "2024-02-01 00:00", "2024-02-01 00:01", "2024-02-01 00:02", "2024-02-01 00:03",
            "2024-02-02 00:00", "2024-02-02 00:01", "2024-02-02 00:02", "2024-02-02 00:03",
        ]),
    })

    pool = build_pool(events, eos_token="[EOS]")
    assert (("X1", "X2", "X3"), "X4") in pool, "pool build wrong"
    assert (("X1", "X2", "X3", "X4"), "[EOS]") in pool, "EOS instance missing"

    r = DemonstrationRetriever(pool, block_on_last=True)
    # query identical to a train prefix ending in X3 -> nearest neighbour is X3->X4
    demos = r.retrieve(["X1", "X2", "X3"], k=1, metric="editsim")
    assert demos[0][1] == "X4", f"editsim retrieval wrong: {demos}"

    # suffix metric on the same query, blocked on last activity X3
    demos_sfx = r.retrieve(["W0", "X2", "X3"], k=2, metric="suffix")
    assert demos_sfx[0][0][-1] == "X3", "suffix block failed"

    print("self-test OK | pool size:", len(pool), "| top-1 editsim demo:", demos[0])
