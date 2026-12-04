#!/usr/bin/env python3
"""LSTM regressor for remaining time (minutes until the last event of the case). Same log, split, architecture sizes and seed as the
next-activity LSTM: embedding 64, 2 LSTM layers of 128, dropout 0.3, Adam 1e-3, batch 512, early stopping on validation loss (patience 3).
Loss: L1 on log1p(minutes) (a median-type target, matched to the MAE evaluation). Optional inputs: --time (elapsed minutes), --lead, --loc.
Writes <out-dir>/rt_full_<tag>.csv (all test prefixes), rt_pred_<tag>.csv (frozen sample), rt_lstm_<tag>_report.json.
Usage:  python rt_lstm.py --log /kaggle/working/cleaned_log.csv --real-dir lstm_real_out --out-dir rt_out --tag lstm
        python rt_lstm.py ... --tag lstm_time_lead_loc --time --lead --loc
NOTE: could not be run where it was written (no torch); run a smoke test first:  --nrows 20000 --max-epochs 1 --no-expect"""
import argparse, json, os, random
import numpy as np, pandas as pd
import torch, torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import Dataset, DataLoader
from rt_common import *

ap = argparse.ArgumentParser()
ap.add_argument("--log", required=True); ap.add_argument("--real-dir", default="lstm_real_out"); ap.add_argument("--out-dir", default="rt_out")
ap.add_argument("--tag", default="lstm"); ap.add_argument("--time", action="store_true"); ap.add_argument("--lead", action="store_true"); ap.add_argument("--loc", action="store_true"); ap.add_argument("--eng", action="store_true", help="add 7 engineered causal features: time to departure, system load (10/60 min), hour and weekday"); ap.add_argument("--case", action="store_true", help="add the 7 categorical case features (airline, airport, flight number/suffix, gate, Schengen flag, geographic area)")
ap.add_argument("--max-epochs", type=int, default=10); ap.add_argument("--patience", type=int, default=3); ap.add_argument("--min-delta", type=float, default=1e-3)
ap.add_argument("--batch", type=int, default=512); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--max-prefix", type=int, default=40)
ap.add_argument("--nrows", type=int, default=None); ap.add_argument("--no-expect", action="store_true")
a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print("[info] device", dev)

tr = load_traces(a.log, a.nrows, CASE_FEATS if a.case else (), eng=a.eng); train, val, test = split(tr, None if a.no_expect else EXPECT)
if a.no_expect and (len(val) == 0 or len(test) == 0):      # smoke test on a head of the log: borrow cases so every code path runs
    print("[smoke] val/test empty on this subset: borrowing the last 400 training cases")
    val, test, train = train.iloc[-400:-200].reset_index(drop=True), train.iloc[-200:].reset_index(drop=True), train.iloc[:-400].reset_index(drop=True)
acts = sorted({x for l in train["acts"] for x in l}); a2i = {s: i + 2 for i, s in enumerate(acts)}      # 0 PAD, 1 UNK
locs = sorted({x for l in train["locs"] for x in l}); l2i = {s: i + 2 for i, s in enumerate(locs)}
NF = (2 if a.time else 0) + (1 if a.lead else 0) + (7 if a.eng else 0)
CF = CASE_FEATS if a.case else []
cmaps = [{v: i + 2 for i, v in enumerate(sorted(set(train[c])))} for c in CF]    # 0 pad, 1 unseen in training

def encode(df):
    out = []
    for r in df.itertuples(index=False):
        t = r.secs; el = (t - t[0]) / 3600.0
        prev = np.concatenate([[0.0], np.diff(t)]) / 3600.0
        f = []
        if a.time: f += [np.log1p(np.maximum(prev, 0)), np.log1p(np.maximum(el, 0))]
        if a.lead: f.append(np.full(len(t), np.clip(r.lead_h, -24, 48) / 24.0))
        if a.eng: f += list(r.eng.T)
        feats = np.stack(f, 1).astype(np.float32) if f else np.zeros((len(t), 0), np.float32)
        rem = (t[-1] - t) / 60.0
        out.append(dict(x=np.array([a2i.get(s, 1) for s in r.acts]), l=np.array([l2i.get(s, 1) for s in r.locs]), f=feats, y=np.log1p(rem).astype(np.float32),
                        cid=str(r.case_id), rem=rem, cf=np.array([cmaps[j].get(getattr(r, c), 1) for j, c in enumerate(CF)], dtype=np.int64)))
    return out

class DS(Dataset):
    def __init__(self, enc):
        self.enc = enc; self.idx = [(i, k) for i, e in enumerate(enc) for k in range(1, len(e["x"]) + 1)]
    def __len__(self): return len(self.idx)
    def __getitem__(self, j):
        i, k = self.idx[j]; e = self.enc[i]; s = max(0, k - a.max_prefix)
        return e["x"][s:k], e["l"][s:k], e["f"][s:k], e["y"][k - 1], e["cf"]

def collate(b):
    L = [len(x[0]) for x in b]; T = max(L); nb = len(b)
    X = torch.zeros(nb, T, dtype=torch.long); Lo = torch.zeros(nb, T, dtype=torch.long); F = torch.zeros(nb, T, NF)
    for i, (x, l, f, y, cf) in enumerate(b):
        X[i, :len(x)] = torch.from_numpy(x); Lo[i, :len(x)] = torch.from_numpy(l)
        if NF: F[i, :len(x)] = torch.from_numpy(f)
    C = torch.tensor(np.stack([x[4] for x in b]), dtype=torch.long) if CF else torch.zeros(nb, 0, dtype=torch.long)
    return X, Lo, F, torch.tensor(L), torch.tensor([x[3] for x in b], dtype=torch.float), C

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(len(acts) + 2, 64, padding_idx=0)
        ind = 64 + NF + (16 if a.loc else 0) + 8 * len(CF)
        if a.loc: self.lemb = nn.Embedding(len(locs) + 2, 16, padding_idx=0)
        self.cemb = nn.ModuleList([nn.Embedding(len(m) + 2, 8, padding_idx=0) for m in cmaps])
        self.lstm = nn.LSTM(ind, 128, num_layers=2, batch_first=True, dropout=0.3); self.drop = nn.Dropout(0.3); self.out = nn.Linear(128, 1)
    def forward(self, X, Lo, F, L, C):
        h = [self.emb(X)]
        if a.loc: h.append(self.lemb(Lo))
        if NF: h.append(F)
        if CF: h.append(torch.cat([e(C[:, j]) for j, e in enumerate(self.cemb)], -1).unsqueeze(1).expand(-1, X.shape[1], -1))
        _, (hn, _) = self.lstm(pack_padded_sequence(torch.cat(h, -1), L.cpu(), batch_first=True, enforce_sorted=False))
        return self.out(self.drop(hn[-1])).squeeze(-1)

E_tr, E_va, E_te = encode(train), encode(val), encode(test)
mk = lambda e, sh: DataLoader(DS(e), batch_size=a.batch, shuffle=sh, collate_fn=collate)
dl_tr, dl_va, dl_te = mk(E_tr, True), mk(E_va, False), mk(E_te, False)
print(f"[info] prefixes train/val/test = {len(dl_tr.dataset)}/{len(dl_va.dataset)}/{len(dl_te.dataset)}  features: time={a.time} lead={a.lead} loc={a.loc} case={a.case}")
net = Net().to(dev); opt = torch.optim.Adam(net.parameters(), lr=1e-3); lossf = nn.L1Loss()

def epoch(dl, train_):
    net.train(train_); tot, n = 0.0, 0
    with torch.set_grad_enabled(train_):
        for X, Lo, F, L, y, C in dl:
            X, Lo, F, y, C = X.to(dev), Lo.to(dev), F.to(dev), y.to(dev), C.to(dev)
            loss = lossf(net(X, Lo, F, L, C), y)
            if train_: opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            tot += loss.item() * len(y); n += len(y)
    return tot / n

best, state, bep, bad = 1e9, None, 0, 0
for ep in range(1, a.max_epochs + 1):
    t_, v_ = epoch(dl_tr, True), epoch(dl_va, False); print(f"[epoch {ep:02d}] train_L1(log)={t_:.4f} val_L1(log)={v_:.4f}", flush=True)
    if v_ < best - a.min_delta: best, bep, bad = v_, ep, 0; state = {k: v.cpu().clone() for k, v in net.state_dict().items()}
    else:
        bad += 1
        if bad >= a.patience: print(f"[info] early stopping at epoch {ep}"); break
net.load_state_dict(state); print(f"[info] best epoch {bep}, val_L1(log) {best:.4f}")

net.eval(); preds = []
with torch.no_grad():
    for X, Lo, F, L, y, C in dl_te: preds.append(net(X.to(dev), Lo.to(dev), F.to(dev), L, C.to(dev)).cpu().numpy())
pred_min = np.clip(np.expm1(np.concatenate(preds)), 0, None)
ids = [f"{e['cid']}#{k}" for e in E_te for k in range(1, len(e["x"]) + 1)]
truth = np.concatenate([e["rem"] for e in E_te]); assert len(ids) == len(pred_min) == len(truth)
full = pd.DataFrame(dict(sample_id=ids, y_true_min=truth, y_pred_min=pred_min)); full.to_csv(os.path.join(a.out_dir, f"rt_full_{a.tag}.csv"), index=False)
sid = pd.read_csv(os.path.join(a.real_dir, "llm_sample_ids.csv"), dtype=str)["sample_id"]
if a.no_expect and not sid.isin(full["sample_id"]).all():
    print("[smoke] frozen-sample ids not in this subset: using the first 100 test prefixes instead"); smp = full.head(100)
else:
    smp = full.set_index("sample_id").loc[sid].reset_index()
smp.to_csv(os.path.join(a.out_dir, f"rt_pred_{a.tag}.csv"), index=False)
rep = dict(tag=a.tag, best_epoch=bep, val_l1_log=best, device=str(dev), features=dict(time=a.time, lead=a.lead, loc=a.loc, case=a.case, eng=a.eng),
           full=metrics(full.y_true_min, full.y_pred_min), sample=metrics(smp.y_true_min, smp.y_pred_min))
json.dump(rep, open(os.path.join(a.out_dir, f"rt_lstm_{a.tag}_report.json"), "w"), indent=1); print(json.dumps(rep, indent=1))
