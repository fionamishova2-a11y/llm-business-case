"""
lstm_baseline.py
================
Tax-style LSTM baseline for next-activity prediction on the Brussels Airport
baggage-handling event log.

Design choices follow Tax, Verenich, La Rosa & Dumas (CAiSE 2017):
  - activity embedding + (optional) time features  -> stacked LSTM -> softmax
  - all prefixes of a trace are training examples
  - an end-of-case token is predicted so the model learns termination

Two things are deliberately built in because they protect thesis validity:
  1. CASE-LEVEL chronological split (by first-event DATE, see Ch 5.3): whole
     cases are assigned so that no prefix of a case appears in both train and
     test (a common leak).
  2. The vocabulary is fitted on TRAIN ONLY; unseen test activities map to <UNK>.

Run a self-contained smoke test (synthetic data, no real log needed):
    python lstm_baseline.py --smoke-test

Run on your real (already-cleaned) log:
    python lstm_baseline.py --data lstm_out/cleaned_log.csv
"""

from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import dataclass, field, asdict
from typing import List, Tuple, Dict, Optional

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import accuracy_score, f1_score


# --------------------------------------------------------------------------- #
# Configuration                                                               #
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    # ---- COLUMN MAPPING: set these to match your real event log -----------
    case_id_col: str = "case:concept:name"     # one row per event; this groups events into traces
    activity_col: str = "concept:name"         # the activity / step label to predict
    timestamp_col: str = "time:timestamp"      # event timestamp (parseable by pandas)

    # ---- special tokens ---------------------------------------------------
    pad_token: str = "[PAD]"
    unk_token: str = "[UNK]"
    eos_token: str = "[EOS]"
    predict_eos: bool = True              # also predict end-of-case (Tax-style)

    # ---- features ---------------------------------------------------------
    use_time_features: bool = False        # since-prev-event & since-case-start (normalised)
    # Case-level lead time (scheduled departure minus the case's first event, hours).
    # Known at prediction time, constant within a case; the same quantity the LLM
    # Control/Inject conditions state in the prompt. Off by default (original model).
    use_lead_time: bool = False
    dep_col: str = "dep_scheduled_deptime"
    # Location of every event (equipment unit that recorded it, e.g. a chute or a check-in desk).
    # It is part of the already-happened prefix, so it is known at prediction time.
    use_location: bool = False
    loc_col: str = "location_id"
    loc_embed_dim: int = 16
    # Case-level categorical features known when the case starts (8-dim embedding each).
    use_case: bool = False
    case_cols: tuple = ("dep_airline", "dep_airport", "dep_flightnumb", "dep_flightsuff",
                        "dep_gate_nbr", "dap_schen_ind", "dap_geog_area")
    case_embed_dim: int = 8
    # Engineered causal per-event features (time to departure, system load 10/60 min, hour and weekday sin/cos).
    use_eng: bool = False
    max_prefix_len: int = 40              # cap prefix length (memory / very long BHS traces)

    # ---- split (case-level, chronological by first-event date) -----------
    # train = Feb 1-15, val = Feb 16, test = Feb 17-20 (2018); see Ch 5.3.

    # ---- model ------------------------------------------------------------
    embed_dim: int = 64
    hidden_dim: int = 128
    num_layers: int = 2
    dropout: float = 0.3

    # ---- training ---------------------------------------------------------
    batch_size: int = 512
    max_epochs: int = 50
    patience: int = 3                     # early-stopping patience on val loss
    min_delta: float = 1e-3               # min val-loss drop that counts as real progress
    lr: float = 1e-3
    grad_clip: float = 1.0
    seed: int = 42

    # ---- analysis ---------------------------------------------------------
    rare_variant_threshold: int = 5       # a variant seen <= this many times in train is "rare"
    # % VERIFY: this is_rare definition (train variant count <= 5) must match the
    # is_rare used for the LLM stratification, or the RQ2 rare/frequent breakdowns
    # will not be comparable across models.

    # ---- output -----------------------------------------------------------
    # Expected case counts (train, val, test) of the date split. Set for the BRU log
    # (277763, 19211, 69771) so a wrong or partial input fails instead of silently
    # changing the split. None disables the check (e.g. for synthetic test data).
    expected_split_sizes: Optional[Tuple[int, int, int]] = None
    out_dir: str = "lstm_out"
    tag: str = ""
    class_weight_power: float = 0.0   # 0 = off; 1 = inverse class frequency; 0.5 = square root of it
    class_weight_max: float = 50.0


# --------------------------------------------------------------------------- #
# Reproducibility / device                                                    #
# --------------------------------------------------------------------------- #
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------- #
# 1. Load log and build traces                                                #
# --------------------------------------------------------------------------- #
def load_traces(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Return one row per CASE with its ordered activity list and start time."""
    df = df.copy()
    df[cfg.timestamp_col] = pd.to_datetime(df[cfg.timestamp_col])
    df = df.sort_values([cfg.case_id_col, cfg.timestamp_col]).reset_index(drop=True)

    E = None
    if cfg.use_eng:
        ts = df[cfg.timestamp_col]
        ts = ts.dt.tz_localize("UTC") if ts.dt.tz is None else ts.dt.tz_convert("UTC")
        dep = pd.to_datetime(df[cfg.dep_col], utc=True)
        ep = pd.Timestamp("1970-01-01", tz="UTC")
        secs = ((ts - ep).dt.total_seconds()).values; depS = ((dep - ep).dt.total_seconds()).values
        case = df[cfg.case_id_col].values
        first = np.flatnonzero(np.r_[True, case[1:] != case[:-1]]); last = np.r_[first[1:], len(df)]
        G = np.sort(secs)
        load = lambda w: (np.searchsorted(G, secs, "left") - np.searchsorted(G, secs - w, "left")).astype(float)
        cnt = last - first
        start_ev = np.repeat(secs[first], cnt); lead_ev = np.repeat((depS[first] - secs[first]) / 3600.0, cnt)
        ttd = np.clip(lead_ev - (secs - start_ev) / 3600.0, -24, 48) / 24.0
        hod = (secs % 86400) / 3600.0; dow = ((secs // 86400) + 3) % 7
        E = np.column_stack([ttd, np.log1p(load(600)) / 8, np.log1p(load(3600)) / 10, np.sin(2 * np.pi * hod / 24),
                             np.cos(2 * np.pi * hod / 24), np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)]).astype(np.float32)

    records = []
    for case_id, g in df.groupby(cfg.case_id_col, sort=False):
        acts = g[cfg.activity_col].astype(str).tolist()
        times = g[cfg.timestamp_col].tolist()
        if len(acts) < 2:                 # need at least one (prefix -> next) pair
            continue
        locs = g[cfg.loc_col].astype(str).tolist() if cfg.use_location else []
        lead_h = 0.0
        if cfg.use_lead_time:
            dep = pd.to_datetime(g[cfg.dep_col].iloc[0], utc=True)
            t0 = pd.Timestamp(times[0])
            t0 = t0.tz_localize("UTC") if t0.tzinfo is None else t0.tz_convert("UTC")
            lead_h = float((dep - t0).total_seconds() / 3600.0)
        records.append({
            "eng": E[g.index.values] if E is not None else None,
            "case_feats": [str(g[c].iloc[0]) for c in cfg.case_cols] if cfg.use_case else [],
            "case_id": case_id,
            "activities": acts,
            "times": times,
            "start": times[0],
            "variant": tuple(acts),
            "lead_h": lead_h,
            "locs": locs,
        })
    traces = pd.DataFrame(records)
    return traces


# --------------------------------------------------------------------------- #
# 2. Case-level chronological split (by first-event date)                     #
# --------------------------------------------------------------------------- #
def split_traces(traces: pd.DataFrame, cfg: Config):
    """Case-level chronological split by first-event date (Ch 5.3):
       train = Feb 1-15, val = Feb 16, test = Feb 17-20, 2018.
       Each whole case is assigned by its start timestamp, so no prefix of a
       case can span two sets (no temporal leakage)."""
    traces = traces.sort_values("start").reset_index(drop=True)
    y   = traces["start"].dt.year
    m   = traces["start"].dt.month
    day = traces["start"].dt.day
    feb = (y == 2018) & (m == 2)

    train = traces[feb & (day <= 15)].reset_index(drop=True)
    val   = traces[feb & (day == 16)].reset_index(drop=True)
    test  = traces[feb & (day >= 17) & (day <= 20)].reset_index(drop=True)

    n = len(train) + len(val) + len(test)
    if n != len(traces):
        raise ValueError(f"{len(traces) - n} cases fall outside Feb 1-20 2018 and would be "
                         f"dropped by the date split; the input is not the expected log.")
    if cfg.expected_split_sizes is not None:
        got = (len(train), len(val), len(test))
        if got != tuple(cfg.expected_split_sizes):
            raise ValueError(f"split sizes {got} differ from the expected "
                             f"{tuple(cfg.expected_split_sizes)}; no fallback split is used.")
    print(f"[split] by date  train(Feb1-15)={len(train)}  "
          f"val(Feb16)={len(val)}  test(Feb17-20)={len(test)}")
    return train, val, test


# --------------------------------------------------------------------------- #
# 3. Vocabulary (fit on train only)                                           #
# --------------------------------------------------------------------------- #
class Vocab:
    def __init__(self, cfg: Config, train_traces: pd.DataFrame):
        acts = set()
        for a in train_traces["activities"]:
            acts.update(a)
        # index 0 = PAD so it is the natural padding value
        self.itos = [cfg.pad_token, cfg.unk_token]
        if cfg.predict_eos:
            self.itos.append(cfg.eos_token)
        self.itos += sorted(acts)
        self.stoi = {s: i for i, s in enumerate(self.itos)}
        self.cfg = cfg
        # location vocabulary (fit on train only); 0 = PAD, 1 = UNK for locations never seen in train
        locs = set()
        if cfg.use_location:
            for l in train_traces["locs"]:
                locs.update(l)
        self.loc_itos = ["[PAD]", "[UNK]"] + sorted(locs)
        self.loc_stoi = {s: i for i, s in enumerate(self.loc_itos)}

        self.case_stoi = []
        for ci in range(len(cfg.case_cols) if cfg.use_case else 0):
            vals = sorted({cf[ci] for cf in train_traces["case_feats"]})
            self.case_stoi.append({v: i + 2 for i, v in enumerate(vals)})   # 0 pad, 1 UNK

    @property
    def case_sizes(self):
        return [len(m) + 2 for m in self.case_stoi]

    @property
    def loc_size(self) -> int:
        return len(self.loc_itos)

    def encode(self, act: str) -> int:
        return self.stoi.get(act, self.stoi[self.cfg.unk_token])

    @property
    def size(self) -> int:
        return len(self.itos)

    @property
    def pad_idx(self) -> int:
        return self.stoi[self.cfg.pad_token]


# --------------------------------------------------------------------------- #
# 4. Prefix generation                                                        #
# --------------------------------------------------------------------------- #
def build_prefixes(traces: pd.DataFrame, vocab: Vocab, cfg: Config,
                   train_variant_counts: Dict[tuple, int]) -> List[dict]:
    """For each trace produce (prefix -> next activity) examples with metadata."""
    samples = []
    for _, row in traces.iterrows():
        acts = list(row["activities"])
        times = list(row["times"])
        if cfg.predict_eos:
            acts = acts + [cfg.eos_token]
            times = times + [times[-1]]   # EOS shares the last timestamp

        locs = (list(row["locs"]) + ["[PAD]"]) if cfg.use_location else []   # EOS has no location

        vfreq = train_variant_counts.get(row["variant"], 0)
        is_rare = vfreq <= cfg.rare_variant_threshold

        # prefixes of length 1 .. len(acts)-1 ; target = next activity
        for k in range(1, len(acts)):
            prefix_acts = acts[max(0, k - cfg.max_prefix_len):k]
            prefix_times = times[max(0, k - cfg.max_prefix_len):k]
            target = acts[k]
            prefix_locs = locs[max(0, k - cfg.max_prefix_len):k]
            samples.append({
                "x": [vocab.encode(a) for a in prefix_acts],
                "loc": [vocab.loc_stoi.get(l, 1) for l in prefix_locs],
                "t": prefix_times,
                "y": vocab.encode(target),
                "eng": (np.asarray(row["eng"][max(0, k - cfg.max_prefix_len):k]) if cfg.use_eng else None),
                "case": ([vocab.case_stoi[i].get(v, 1) for i, v in enumerate(row["case_feats"])] if cfg.use_case else []),
                "prefix_len": k,
                "is_rare": is_rare,
                "case_id": row["case_id"],
                "lead": float(row["lead_h"]) if "lead_h" in row else 0.0,
                # unique, reproducible key for joining with the LLM predictions.
                # % VERIFY: llm_predictor_v3.py must build sample_id identically.
                "sample_id": f'{row["case_id"]}#{k}',
                # raw prefix as activity names joined by ' | '; llm_predictor_v3.py
                # reads this column and splits on ' | ' (see its line ~300).
                "prefix": " | ".join(prefix_acts),
            })
    return samples


def n_features(cfg: Config) -> int:
    """Width of the per-event feature vector (2 placeholders if no feature is on,
    which keeps the original model's behaviour unchanged)."""
    if not (cfg.use_time_features or cfg.use_lead_time or cfg.use_eng):
        return 2
    return (2 if cfg.use_time_features else 0) + (1 if cfg.use_lead_time else 0) + (7 if cfg.use_eng else 0)


def lead_feature(lead_h: float) -> float:
    """Lead time in hours, clipped to [-24, 48] and scaled to about [-1, 2]."""
    return float(np.clip(lead_h, -24.0, 48.0) / 24.0)


def time_features(prefix_times, cfg: Config, lead_h: float = 0.0, eng=None) -> List[List[float]]:
    """Per-event features. Tax-style temporal features (time since previous event and
    since case start, hours, log1p-scaled) if use_time_features; the case lead time
    (constant over the prefix) if use_lead_time."""
    if not (cfg.use_time_features or cfg.use_lead_time or cfg.use_eng):
        return [[0.0, 0.0] for _ in prefix_times]
    t0 = prefix_times[0]
    feats = []
    prev = t0
    lf = lead_feature(lead_h)
    for ti, t in enumerate(prefix_times):
        row = []
        if cfg.use_time_features:
            since_prev = (t - prev).total_seconds() / 3600.0
            since_start = (t - t0).total_seconds() / 3600.0
            row += [np.log1p(max(since_prev, 0.0)), np.log1p(max(since_start, 0.0))]
        if cfg.use_lead_time:
            row.append(lf)
        if cfg.use_eng:
            row += [float(v) for v in eng[ti]]
        feats.append(row)
        prev = t
    return feats


# --------------------------------------------------------------------------- #
# 5. Dataset / collate                                                        #
# --------------------------------------------------------------------------- #
class PrefixDataset(Dataset):
    def __init__(self, samples, cfg):
        self.cfg = cfg
        self.x = [s["x"] for s in samples]
        self.y = [s["y"] for s in samples]
        self.l = [s["loc"] if s["loc"] else [0] * len(s["x"]) for s in samples]
        # 预先把时间特征算好（一次性），不再每轮用 pandas 重算
        self.t = [time_features(s["t"], cfg, s.get("lead", 0.0), s.get("eng")) for s in samples]
        self.c = [s["case"] if s["case"] else [0] for s in samples]

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return {"x": self.x[i], "t": self.t[i], "y": self.y[i], "l": self.l[i], "c": self.c[i], "len": len(self.x[i])}


def make_collate(pad_idx: int):
    def collate(batch):
        lengths = [b["len"] for b in batch]
        maxlen = max(lengths)
        n_tf = len(batch[0]["t"][0])
        xs, tfs, ys, ls = [], [], [], []
        for b in batch:
            pad = maxlen - b["len"]
            xs.append(b["x"] + [pad_idx] * pad)
            ls.append(b["l"] + [0] * pad)
            tfs.append(b["t"] + [[0.0] * n_tf] * pad)
            ys.append(b["y"])
        return (
            torch.tensor(xs, dtype=torch.long),
            torch.tensor(tfs, dtype=torch.float),
            torch.tensor(lengths, dtype=torch.long),
            torch.tensor(ys, dtype=torch.long),
            torch.tensor(ls, dtype=torch.long),
            torch.tensor([b["c"] for b in batch], dtype=torch.long),
        )
    return collate


# --------------------------------------------------------------------------- #
# 6. Model                                                                    #
# --------------------------------------------------------------------------- #
class LSTMNextActivity(nn.Module):
    def __init__(self, cfg: Config, vocab_size: int, pad_idx: int, n_time_feats: int, n_locs: int = 2, case_sizes=()):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, cfg.embed_dim, padding_idx=pad_idx)
        use_feats = cfg.use_time_features or cfg.use_lead_time or cfg.use_eng
        in_dim = cfg.embed_dim + (n_time_feats if use_feats else 0)
        self.use_loc = cfg.use_location
        if self.use_loc:
            self.loc_embed = nn.Embedding(n_locs, cfg.loc_embed_dim, padding_idx=0)
            in_dim += cfg.loc_embed_dim
        self.use_case = cfg.use_case
        if self.use_case:
            self.case_embeds = nn.ModuleList([nn.Embedding(n, cfg.case_embed_dim, padding_idx=0) for n in case_sizes])
            in_dim += cfg.case_embed_dim * len(case_sizes)
        self.lstm = nn.LSTM(
            in_dim, cfg.hidden_dim, num_layers=cfg.num_layers,
            batch_first=True, dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
        )
        self.drop = nn.Dropout(cfg.dropout)
        self.fc = nn.Linear(cfg.hidden_dim, vocab_size)
        self.use_time = cfg.use_time_features or cfg.use_lead_time or cfg.use_eng


    def forward(self, x, tf, lengths, loc=None, case=None):
        emb = self.embed(x)                               # (B, T, E)
        if self.use_case:
            ce = torch.cat([m(case[:, i]) for i, m in enumerate(self.case_embeds)], dim=-1)   # (B, C*d)
            emb = torch.cat([emb, ce.unsqueeze(1).expand(-1, emb.size(1), -1)], dim=-1)
        if self.use_loc:
            emb = torch.cat([emb, self.loc_embed(loc)], dim=-1)
        if self.use_time:
            emb = torch.cat([emb, tf], dim=-1)            # (B, T, E + F)
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True,
                                      enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)
        last = h_n[-1]                                    # final layer's hidden state
        return self.fc(self.drop(last))                  # (B, vocab)


# --------------------------------------------------------------------------- #
# 7. Train / evaluate                                                         #
# --------------------------------------------------------------------------- #
def run_epoch(model, loader, device, criterion, optimizer=None, grad_clip=1.0):
    train = optimizer is not None
    model.train() if train else model.eval()
    total_loss, n = 0.0, 0
    n_batches = len(loader)
    torch.set_grad_enabled(train)
    for bi, (x, tf, lengths, y, loc, cs) in enumerate(loader):
        x, tf, lengths, y, loc, cs = x.to(device), tf.to(device), lengths.to(device), y.to(device), loc.to(device), cs.to(device)
        logits = model(x, tf, lengths, loc, cs)
        loss = criterion(logits, y)
        if train:
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        total_loss += loss.item() * len(y)
        n += len(y)
        if train and (bi + 1) % 300 == 0:
            print(f"    batch {bi+1}/{n_batches}  running_loss={total_loss/n:.4f}", flush=True)
    return total_loss / max(n, 1)


@torch.no_grad()
def predict(model, loader, device, pad_idx, unk_idx):
    model.eval()
    preds, trues = [], []
    for x, tf, lengths, y, loc, cs in loader:
        x, tf, lengths, loc, cs = x.to(device), tf.to(device), lengths.to(device), loc.to(device), cs.to(device)
        logits = model(x, tf, lengths, loc, cs)
        logits[:, pad_idx] = float('-inf')   # mask [PAD]
        logits[:, unk_idx] = float('-inf')   # mask [UNK]
        preds.append(logits.argmax(1).cpu().numpy())
        trues.append(y.numpy())
    return np.concatenate(preds), np.concatenate(trues)


def stratified_report(test_samples, y_true, y_pred, vocab: Vocab, eval_labels) -> dict:
    """Overall + per-prefix-length + rare/frequent breakdowns.
    These are exactly the strata RQ2 compares the LLM against."""
    df = pd.DataFrame({
        "prefix_len": [s["prefix_len"] for s in test_samples],
        "is_rare": [s["is_rare"] for s in test_samples],
        "y_true": y_true,
        "y_pred": y_pred,
    })

    def metrics(sub):
        if len(sub) == 0:
            return {"n": 0, "accuracy": None, "macro_f1": None}
        # macro-F1 over the FULL evaluation label set (48 real activities + EOS,
        # PAD/UNK excluded), unified with the LLM pipeline for a fair RQ1
        # comparison. Classes absent from a stratum contribute F1=0, so these
        # values are lower than a present-labels-only macro-F1 by design.
        return {
            "n": int(len(sub)),
            "accuracy": round(accuracy_score(sub.y_true, sub.y_pred), 4),
            "macro_f1": round(f1_score(sub.y_true, sub.y_pred, labels=eval_labels,
                                       average="macro", zero_division=0), 4),
        }

    report = {"overall": metrics(df)}
    report["by_rarity"] = {
        "rare": metrics(df[df.is_rare]),
        "frequent": metrics(df[~df.is_rare]),
    }
    report["by_prefix_len"] = {
        int(k): metrics(g) for k, g in df.groupby("prefix_len") if k <= 15
    }
    return report, df


# --------------------------------------------------------------------------- #
# 8. Orchestration                                                            #
# --------------------------------------------------------------------------- #
def main(df: pd.DataFrame, cfg: Config):
    set_seed(cfg.seed)
    device = get_device()
    os.makedirs(cfg.out_dir, exist_ok=True)
    print(f"[info] device = {device}")

    traces = load_traces(df, cfg)
    print(f"[info] usable cases: {len(traces)}")
    train_t, val_t, test_t = split_traces(traces, cfg)
    print(f"[info] cases  train/val/test = {len(train_t)}/{len(val_t)}/{len(test_t)}")

    vocab = Vocab(cfg, train_t)
    print(f"[info] vocabulary size (incl. specials): {vocab.size}")

    # guard: any activity in val/test that train never saw becomes [UNK] and
    # silently corrupts macro-F1. After t=500 rare removal all 48 classes should
    # appear in the Feb 1-15 training window; fail loudly if not.
    seen = set(vocab.stoi)
    for name, split in [("val", val_t), ("test", test_t)]:
        acts = set().union(*[set(a) for a in split["activities"]]) if len(split) else set()
        missing = acts - seen
        assert not missing, f"{name} activities unseen in train (would map to UNK): {missing}"

    # evaluation label set for macro-F1: every class except PAD and UNK, i.e.
    # 48 real activities + EOS = 49. Shared with the LLM pipeline so the RQ1
    # macro-F1 comparison is fair. EOS is included by design.
    exclude = {vocab.stoi[cfg.pad_token], vocab.stoi[cfg.unk_token]}
    eval_labels = [i for i in range(vocab.size) if i not in exclude]
    print(f"[info] macro-F1 label set size: {len(eval_labels)} "
          f"(expected 49 = 48 activities + EOS)")

    train_variant_counts = train_t["variant"].value_counts().to_dict()

    train_s = build_prefixes(train_t, vocab, cfg, train_variant_counts)
    val_s = build_prefixes(val_t, vocab, cfg, train_variant_counts)
    test_s = build_prefixes(test_t, vocab, cfg, train_variant_counts)
    print(f"[info] prefixes train/val/test = {len(train_s)}/{len(val_s)}/{len(test_s)}")

    collate = make_collate(vocab.pad_idx)
    train_dl = DataLoader(PrefixDataset(train_s, cfg), batch_size=cfg.batch_size,
                          shuffle=True, collate_fn=collate)
    val_dl = DataLoader(PrefixDataset(val_s, cfg), batch_size=cfg.batch_size,
                        shuffle=False, collate_fn=collate)
    test_dl = DataLoader(PrefixDataset(test_s, cfg), batch_size=cfg.batch_size,
                         shuffle=False, collate_fn=collate)

    n_tf = n_features(cfg)
    if cfg.use_location:
        for nm, smp in [("val", val_s), ("test", test_s)]:
            unk = sum(1 for s_ in smp if s_["loc"][-1] == 1) / max(len(smp), 1)
            print(f"[info] {nm} prefixes whose last location is unseen in train (-> UNK): {unk:.4f}")
    model = LSTMNextActivity(cfg, vocab.size, vocab.pad_idx, n_tf, vocab.loc_size, vocab.case_sizes).to(device)
    if cfg.class_weight_power > 0:
        cnt = np.bincount([s_["y"] for s_ in train_s], minlength=vocab.size).astype(float)
        wts = np.ones(vocab.size); nz = cnt > 0
        wts[nz] = (cnt[nz].sum() / (nz.sum() * cnt[nz])) ** cfg.class_weight_power
        wts = wts / ((wts[nz] * cnt[nz]).sum() / cnt[nz].sum())      # mean weight over the training samples = 1
        wts = np.minimum(wts, cfg.class_weight_max)                  # then cap the largest weights
        print(f"[info] class weights (power {cfg.class_weight_power}, cap {cfg.class_weight_max}): min {wts[nz].min():.3f}  max {wts[nz].max():.3f}  median {np.median(wts[nz]):.3f}")
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(wts, dtype=torch.float, device=device))
    else:
        criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    best_val, best_state, best_epoch, bad = float("inf"), None, 0, 0
    for epoch in range(1, cfg.max_epochs + 1):
        tr = run_epoch(model, train_dl, device, criterion, optimizer, cfg.grad_clip)
        va = run_epoch(model, val_dl, device, criterion)
        print(f"[epoch {epoch:02d}] train_loss={tr:.4f}  val_loss={va:.4f}", flush=True)
        if va < best_val - cfg.min_delta:
            best_val, best_epoch, bad = va, epoch, 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                print(f"[info] early stopping at epoch {epoch} "
                      f"(no val improvement >= {cfg.min_delta} for {cfg.patience} epochs)")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"[info] best checkpoint from epoch {best_epoch} (val_loss={best_val:.4f})")

    y_pred, y_true = predict(model, test_dl, device,
                         vocab.stoi[cfg.pad_token], vocab.stoi[cfg.unk_token])
    report, pred_df = stratified_report(test_s, y_true, y_pred, vocab, eval_labels)
    report["best_epoch"] = best_epoch

    # decode predictions back to activity labels for the LLM-comparison file
    pred_df["sample_id"] = [s["sample_id"] for s in test_s]
    pred_df["case_id"] = [s["case_id"] for s in test_s]
    pred_df["prefix"] = [s["prefix"] for s in test_s]   # ' | '-joined activity names
    pred_df["y_true_label"] = [vocab.itos[i] for i in pred_df["y_true"]]
    pred_df["y_pred_label"] = [vocab.itos[i] for i in pred_df["y_pred"]]
    # sample_id first so the join key is obvious in the CSV
    cols = ["sample_id", "case_id", "prefix_len", "is_rare", "prefix",
            "y_true", "y_pred", "y_true_label", "y_pred_label"]
    pred_df = pred_df[cols]

    pred_path = os.path.join(cfg.out_dir, "test_predictions.csv")
    report["features"] = dict(time=cfg.use_time_features, lead=cfg.use_lead_time, loc=cfg.use_location,
                              case=cfg.use_case, eng=cfg.use_eng, seed=cfg.seed, class_weight_power=cfg.class_weight_power)
    pred_df.to_csv(pred_path, index=False)
    torch.save(model.state_dict(), os.path.join(cfg.out_dir, "model.pt"))
    with open(os.path.join(cfg.out_dir, "vocab.json"), "w") as f:
        json.dump(vocab.itos, f, ensure_ascii=False, indent=2)
    if cfg.use_location:
        with open(os.path.join(cfg.out_dir, "vocab_locations.json"), "w") as f:
            json.dump(vocab.loc_itos, f, ensure_ascii=False)
    with open(os.path.join(cfg.out_dir, "report.json"), "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    with open(os.path.join(cfg.out_dir, "config.json"), "w") as f:
        json.dump(asdict(cfg), f, ensure_ascii=False, indent=2)

    print(chr(10) + "=== RESULTS (RQ1 backbone) ===")
    print(json.dumps(report["overall"], indent=2))
    print("Rare vs frequent (feeds RQ2):", json.dumps(report["by_rarity"]))
    print(chr(10) + f"[info] artifacts written to ./{cfg.out_dir}/")
    print(f"[info] same test set saved for the LLM comparison -> {pred_path}")
    return report


# --------------------------------------------------------------------------- #
# Synthetic log for the smoke test                                            #
# --------------------------------------------------------------------------- #
def synthetic_log(n_cases: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    base = pd.Timestamp("2018-02-01")
    for cid in range(n_cases):
        # two different routing logics (kept only to exercise the code paths)
        if rng.random() < 0.5:
            steps = ["CHECKIN", "SCREEN", "SORT_A", "LOAD"]
        else:
            steps = ["CHECKIN", "SCREEN", "CUSTOMS", "SORT_B", "LOAD"]
        # occasionally inject a rare detour (early baggage storage)
        if rng.random() < 0.12:
            steps = steps[:2] + ["EBS"] + steps[2:]
        # spread starts across Feb 1-20 so the date split has all three sets
        t = base + pd.Timedelta(days=int(rng.integers(0, 20)),
                                minutes=int(rng.integers(0, 60 * 24)))
        for s in steps:
            t = t + pd.Timedelta(minutes=int(rng.integers(1, 30)))
            rows.append({"case:concept:name": f"BAG{cid:05d}",
                         "concept:name": s,
                         "time:timestamp": t})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# CLI                                                                         #
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default=None, help="path to (cleaned) event-log CSV")
    ap.add_argument("--smoke-test", action="store_true",
                    help="run on internally generated synthetic data")
    ap.add_argument("--out-dir", type=str, default="lstm_out")
    ap.add_argument("--time", action="store_true"); ap.add_argument("--lead", action="store_true")
    ap.add_argument("--loc", action="store_true"); ap.add_argument("--case", action="store_true")
    ap.add_argument("--eng", action="store_true"); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cw-power", type=float, default=0.0, help="class-weight exponent: 0 off, 0.5 sqrt-inverse frequency, 1 inverse frequency")
    ap.add_argument("--cw-max", type=float, default=50.0)
    ap.add_argument("--expect", action="store_true", help="enforce the BRU split sizes (277763, 19211, 69771)")
    args = ap.parse_args()

    cfg = Config(out_dir=args.out_dir, use_time_features=args.time, use_lead_time=args.lead, use_location=args.loc,
                 use_case=args.case, use_eng=args.eng, seed=args.seed, class_weight_power=args.cw_power, class_weight_max=args.cw_max,
                 expected_split_sizes=(277763, 19211, 69771) if args.expect else None)

    if args.smoke_test:
        print("[info] SMOKE TEST on synthetic data")
        data = synthetic_log()
    elif args.data:
        data = pd.read_csv(args.data)
    else:
        raise SystemExit("Provide --data path/to/log.csv  or  --smoke-test")

    main(data, cfg)
