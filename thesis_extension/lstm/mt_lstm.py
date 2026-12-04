#!/usr/bin/env python3
"""Multi-task LSTM: ONE shared encoder, two heads. Head 1: next activity (49-way classification, [EOS] included). Head 2: remaining time (L1 on log1p minutes).
Loss = CE(next activity, optional class weights) + lam * L1(log remaining time). Same log, split, architecture sizes, optimiser and early stopping as the
single-task scripts (rt_lstm.py, lstm_loc_x.py); the only change is the second head. Early stopping watches the validation loss of the sum.
Writes <out-dir>/mt_full_<tag>.csv (all test prefixes: both tasks), rt_full_<tag>.csv + rt_pred_<tag>.csv (remaining time, same format as rt_lstm.py),
mt_pred_<tag>.csv (frozen sample, both tasks) and mt_<tag>_report.json (full-test metrics, frozen-sample metrics raw and population-weighted).
Usage:  python mt_lstm.py --log /kaggle/working/cleaned_log.csv --real-dir lstm_real_out --out-dir rt_out --tag mt_lead_loc --lead --loc
        add --lam 0.5 to change the weight of the time loss, --cw-power 0.5 for class weights on the activity head
NOTE: written where torch is not installed; run a smoke test first:  --nrows 20000 --max-epochs 1 --no-expect"""
import argparse, json, os, random
import numpy as np, pandas as pd
import torch, torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import Dataset, DataLoader
from rt_common import *

ap = argparse.ArgumentParser()
ap.add_argument("--log", required=True); ap.add_argument("--real-dir", default="lstm_real_out"); ap.add_argument("--out-dir", default="rt_out")
ap.add_argument("--tag", default="mt"); ap.add_argument("--time", action="store_true"); ap.add_argument("--lead", action="store_true"); ap.add_argument("--loc", action="store_true")
ap.add_argument("--eng", action="store_true"); ap.add_argument("--case", action="store_true")
ap.add_argument("--lam", type=float, default=1.0, help="weight of the remaining-time loss"); ap.add_argument("--cw-power", type=float, default=0.0); ap.add_argument("--cw-max", type=float, default=50.0)
ap.add_argument("--max-epochs", type=int, default=10); ap.add_argument("--patience", type=int, default=3); ap.add_argument("--min-delta", type=float, default=1e-3)
ap.add_argument("--batch", type=int, default=512); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--max-prefix", type=int, default=40)
ap.add_argument("--nrows", type=int, default=None); ap.add_argument("--no-expect", action="store_true")
a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print("[info] device", dev)

tr = load_traces(a.log, a.nrows, CASE_FEATS if a.case else (), eng=a.eng); train, val, test = split(tr, None if a.no_expect else EXPECT)
if a.no_expect and (len(val) == 0 or len(test) == 0):
    print("[smoke] val/test empty on this subset: borrowing the last 400 training cases")
    val, test, train = train.iloc[-400:-200].reset_index(drop=True), train.iloc[-200:].reset_index(drop=True), train.iloc[:-400].reset_index(drop=True)
acts = sorted({x for l in train["acts"] for x in l}); a2i = {s: i + 2 for i, s in enumerate(acts)}      # input ids: 0 PAD, 1 UNK
K = len(acts); LABELS = acts + ["[EOS]"]; a2c = {s: i for i, s in enumerate(acts)}                     # classes 0..K-1 activities, K = [EOS]
locs = sorted({x for l in train["locs"] for x in l}); l2i = {s: i + 2 for i, s in enumerate(locs)}
NF = (2 if a.time else 0) + (1 if a.lead else 0) + (7 if a.eng else 0)
CF = CASE_FEATS if a.case else []
cmaps = [{v: i + 2 for i, v in enumerate(sorted(set(train[c])))} for c in CF]
vcount = train["variant"].value_counts().to_dict()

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
        nxt = [a2c.get(s, -100) for s in r.acts[1:]] + [K]                       # next activity of prefix k = acts[k]; last prefix -> [EOS]
        out.append(dict(x=np.array([a2i.get(s, 1) for s in r.acts]), l=np.array([l2i.get(s, 1) for s in r.locs]), f=feats, y=np.log1p(rem).astype(np.float32),
                        ya=np.array(nxt, dtype=np.int64), cid=str(r.case_id), rem=rem, rare=bool(vcount.get(r.variant, 0) <= 5), lead_h=float(r.lead_h),
                        cf=np.array([cmaps[j].get(getattr(r, c), 1) for j, c in enumerate(CF)], dtype=np.int64), acts=r.acts))
    return out

class DS(Dataset):
    def __init__(self, enc):
        self.enc = enc; self.idx = [(i, k) for i, e in enumerate(enc) for k in range(1, len(e["x"]) + 1)]
    def __len__(self): return len(self.idx)
    def __getitem__(self, j):
        i, k = self.idx[j]; e = self.enc[i]; s = max(0, k - a.max_prefix)
        return e["x"][s:k], e["l"][s:k], e["f"][s:k], e["y"][k - 1], e["cf"], e["ya"][k - 1]

def collate(b):
    L = [len(x[0]) for x in b]; T = max(L); nb = len(b)
    X = torch.zeros(nb, T, dtype=torch.long); Lo = torch.zeros(nb, T, dtype=torch.long); F = torch.zeros(nb, T, NF)
    for i, (x, l, f, y, cf, ya) in enumerate(b):
        X[i, :len(x)] = torch.from_numpy(x); Lo[i, :len(x)] = torch.from_numpy(l)
        if NF: F[i, :len(x)] = torch.from_numpy(f)
    C = torch.tensor(np.stack([x[4] for x in b]), dtype=torch.long) if CF else torch.zeros(nb, 0, dtype=torch.long)
    return X, Lo, F, torch.tensor(L), torch.tensor([x[3] for x in b], dtype=torch.float), C, torch.tensor([x[5] for x in b], dtype=torch.long)

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(len(acts) + 2, 64, padding_idx=0)
        ind = 64 + NF + (16 if a.loc else 0) + 8 * len(CF)
        if a.loc: self.lemb = nn.Embedding(len(locs) + 2, 16, padding_idx=0)
        self.cemb = nn.ModuleList([nn.Embedding(len(m) + 2, 8, padding_idx=0) for m in cmaps])
        self.lstm = nn.LSTM(ind, 128, num_layers=2, batch_first=True, dropout=0.3); self.drop = nn.Dropout(0.3)
        self.out = nn.Linear(128, 1); self.cls = nn.Linear(128, K + 1)
    def forward(self, X, Lo, F, L, C):
        h = [self.emb(X)]
        if a.loc: h.append(self.lemb(Lo))
        if NF: h.append(F)
        if CF: h.append(torch.cat([e(C[:, j]) for j, e in enumerate(self.cemb)], -1).unsqueeze(1).expand(-1, X.shape[1], -1))
        _, (hn, _) = self.lstm(pack_padded_sequence(torch.cat(h, -1), L.cpu(), batch_first=True, enforce_sorted=False))
        z = self.drop(hn[-1]); return self.cls(z), self.out(z).squeeze(-1)

E_tr, E_va, E_te = encode(train), encode(val), encode(test)
mk = lambda e, sh: DataLoader(DS(e), batch_size=a.batch, shuffle=sh, collate_fn=collate)
dl_tr, dl_va, dl_te = mk(E_tr, True), mk(E_va, False), mk(E_te, False)
print(f"[info] prefixes train/val/test = {len(dl_tr.dataset)}/{len(dl_va.dataset)}/{len(dl_te.dataset)}  features: time={a.time} lead={a.lead} loc={a.loc} case={a.case} eng={a.eng}  lam={a.lam} cw_power={a.cw_power}")
net = Net().to(dev); opt = torch.optim.Adam(net.parameters(), lr=1e-3); l1 = nn.L1Loss()
if a.cw_power > 0:
    cnt = np.bincount(np.concatenate([e["ya"] for e in E_tr]).clip(min=0), minlength=K + 1).astype(float); nz = cnt > 0
    w = np.ones(K + 1); w[nz] = (cnt[nz].sum() / (nz.sum() * cnt[nz])) ** a.cw_power; w = w / ((w[nz] * cnt[nz]).sum() / cnt[nz].sum()); w = np.minimum(w, a.cw_max)
    print(f"[info] class weights (power {a.cw_power}, cap {a.cw_max}): min {w[nz].min():.3f} max {w[nz].max():.3f} median {np.median(w[nz]):.3f}")
    ce = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float, device=dev), ignore_index=-100)
else:
    ce = nn.CrossEntropyLoss(ignore_index=-100)

def epoch(dl, train_):
    net.train(train_); tot = [0.0, 0.0]; n = 0
    with torch.set_grad_enabled(train_):
        for X, Lo, F, L, y, C, ya in dl:
            X, Lo, F, y, C, ya = X.to(dev), Lo.to(dev), F.to(dev), y.to(dev), C.to(dev), ya.to(dev)
            lg, rg = net(X, Lo, F, L, C); lc, lr = ce(lg, ya), l1(rg, y); loss = lc + a.lam * lr
            if train_: opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            tot[0] += lc.item() * len(y); tot[1] += lr.item() * len(y); n += len(y)
    return tot[0] / n, tot[1] / n

best, state, bep, bad = 1e9, None, 0, 0
for ep in range(1, a.max_epochs + 1):
    tc, tl = epoch(dl_tr, True); vc, vl = epoch(dl_va, False); v_ = vc + a.lam * vl
    print(f"[epoch {ep:02d}] train CE={tc:.4f} L1(log)={tl:.4f} | val CE={vc:.4f} L1(log)={vl:.4f} sum={v_:.4f}", flush=True)
    if v_ < best - a.min_delta: best, bep, bad = v_, ep, 0; state = {k: v.cpu().clone() for k, v in net.state_dict().items()}
    else:
        bad += 1
        if bad >= a.patience: print(f"[info] early stopping at epoch {ep}"); break
net.load_state_dict(state); print(f"[info] best epoch {bep}, val sum {best:.4f}")

net.eval(); pc, pr = [], []
with torch.no_grad():
    for X, Lo, F, L, y, C, ya in dl_te:
        lg, rg = net(X.to(dev), Lo.to(dev), F.to(dev), L, C.to(dev)); pc.append(lg.argmax(1).cpu().numpy()); pr.append(rg.cpu().numpy())
pc = np.concatenate(pc); pred_min = np.clip(np.expm1(np.concatenate(pr)), 0, None)
rows = [(f"{e['cid']}#{k}", e["cid"], k, e["rare"], e["lead_h"], e["rem"][k - 1], (LABELS[e["ya"][k - 1]] if e["ya"][k - 1] >= 0 else "__UNSEEN__")) for e in E_te for k in range(1, len(e["x"]) + 1)]
full = pd.DataFrame(rows, columns=["sample_id", "case_id", "prefix_len", "is_rare", "lead_h", "y_true_min", "y_true_label"])
full["lead_bucket"] = lead_bucket(full["lead_h"].values); full["y_pred_min"] = pred_min; full["y_pred_label"] = [LABELS[i] for i in pc]
assert len(full) == len(pc) == len(pred_min)
full.drop(columns=["lead_h"]).to_csv(os.path.join(a.out_dir, f"mt_full_{a.tag}.csv"), index=False)
full[["sample_id", "y_true_min", "y_pred_min"]].to_csv(os.path.join(a.out_dir, f"rt_full_{a.tag}.csv"), index=False)

def macro_f1(y, p):
    f = []
    for c in LABELS:
        tp = np.sum((y == c) & (p == c)); fp = np.sum((y != c) & (p == c)); fn = np.sum((y == c) & (p != c)); d = 2 * tp + fp + fn; f.append(2 * tp / d if d else 0.0)
    return float(np.mean(f))
def nap_metrics(d):
    y, p = d.y_true_label.values, d.y_pred_label.values; r = d.is_rare.values
    return dict(n=len(d), accuracy=float((y == p).mean()), macro_f1=macro_f1(y, p), acc_rare=float((y == p)[r].mean()) if r.any() else None, acc_frequent=float((y == p)[~r].mean()))
def wmean(vals, strat, pop):
    """population-weighted mean: sum_s share_s * mean_s over strata that have sample items"""
    s = pd.Series(vals).groupby(np.asarray(strat)).mean(); sh = pop[s.index] / pop[s.index].sum(); return float((s * sh).sum())

sid = pd.read_csv(os.path.join(a.real_dir, "llm_sample_ids.csv"), dtype=str)["sample_id"]
if a.no_expect and not sid.isin(full["sample_id"]).all():
    print("[smoke] frozen-sample ids not in this subset: using the first 100 test prefixes instead"); smp = full.head(100)
else:
    smp = full.set_index("sample_id").loc[sid].reset_index()
smp.drop(columns=["lead_h"], errors="ignore").to_csv(os.path.join(a.out_dir, f"mt_pred_{a.tag}.csv"), index=False)
smp[["sample_id", "y_true_min", "y_pred_min"]].to_csv(os.path.join(a.out_dir, f"rt_pred_{a.tag}.csv"), index=False)
strat_all = full["is_rare"].astype(str) + "|" + full["lead_bucket"].astype(str); pop = strat_all.value_counts().astype(float)
strat_s = (smp["is_rare"].astype(str) + "|" + smp["lead_bucket"].astype(str)).values
ae = np.abs(smp.y_true_min.values - smp.y_pred_min.values); okv = (smp.y_true_label.values == smp.y_pred_label.values).astype(float)
bymp = {int(k): float((g.y_true_label == g.y_pred_label).mean()) for k, g in full.groupby("prefix_len") if k <= 5}
rep = dict(tag=a.tag, best_epoch=bep, val_sum=best, lam=a.lam, cw_power=a.cw_power, device=str(dev),
           features=dict(time=a.time, lead=a.lead, loc=a.loc, case=a.case, eng=a.eng),
           nap_full=nap_metrics(full), nap_acc_by_prefix_len=bymp, rt_full=metrics(full.y_true_min, full.y_pred_min),
           nap_sample=dict(accuracy_raw=float(okv.mean()), accuracy_population_weighted=wmean(okv, strat_s, pop)),
           rt_sample=dict(mae_raw=float(ae.mean()), mae_population_weighted=wmean(ae, strat_s, pop), **{k + "_raw": v for k, v in metrics(smp.y_true_min, smp.y_pred_min).items() if k != "mae"}))
json.dump(rep, open(os.path.join(a.out_dir, f"mt_{a.tag}_report.json"), "w"), indent=1); print(json.dumps(rep, indent=1))
