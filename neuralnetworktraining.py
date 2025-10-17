"""
train_landmarks_with_helpers.py
Train a 1D Conv landmark detector that uses:
  - Raw channels: [elec_raw, opt_raw, ref_raw]  (≈5 kHz)
  - Helper channels (same length): 40 ms moving-average of each raw channel
    (computed at native fs to avoid resampling artifacts / length mismatch)

Targets: 7 landmarks (heatmaps), using gaussian around annotated indices.
Outputs: best/last checkpoints + CSV (actual vs predicted times and errors).

Assumes NPZ files created by your saver (keys: x_raw, fs, t0, t_start, t_end, length,
landmarks (idx), heatmaps (optional), base_name, abf_file). If heatmaps are zero or
missing, we regenerate from landmark indices.

Dependencies: numpy, pandas, torch, tqdm
"""

import os, glob, math, time, warnings
from typing import List, Optional, Dict

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

warnings.filterwarnings("ignore")

# =========================
# Config
# =========================
class Cfg:
    dataset_root = r"E:\Neural Network Trained"
    cache_dir    = os.path.join(dataset_root, "_preprocessed_cache_exact")  # <== your NPZ dir
    out_dir      = dataset_root

    batch_size = 4
    epochs     = 20
    lr         = 3e-3
    weight_decay = 1e-4
    num_workers  = 0
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # landmark & heatmap
    sigma_samples = 4               # gaussian sigma in samples
    peak_thr      = 0.60

    # split
    val_split   = 0.2
    random_seed = 42

    # helper features
    helper_win_ms = 40.0            # moving average window (ms) at native fs (same length)

    # training niceties
    early_stop_patience = 5
    min_epochs          = 5

cfg = Cfg()

MARKS = [
    "opt_base", "opt_plateau", "opt_end",
    "elec_entry_base", "elec_entry_peak", "elec_exit_peak", "elec_exit_base",
]
MARK_TO_CHANNEL = {
    # which raw channel to read predicted value from (optical vs electrical)
    "opt_base": 1, "opt_plateau": 1, "opt_end": 1,
    "elec_entry_base": 0, "elec_entry_peak": 0,
    "elec_exit_peak": 0, "elec_exit_base": 0,
}

# =========================
# Utils
# =========================
def safe_array(x, dtype=np.float32):
    if isinstance(x, np.ndarray):
        a = x.astype(dtype, copy=False)
    else:
        a = np.asarray(x, dtype=dtype)
    if a.ndim == 0:
        a = a.reshape(1)
    mask = ~np.isfinite(a)
    if mask.any():
        a = a.copy()
        a[mask] = 0.0
    return a

def gauss_heatmap(L: int, center: int, sigma: float):
    hm = np.zeros(L, dtype=np.float32)
    if center is None or center < 0 or center >= L: 
        return hm
    xs = np.arange(L, dtype=np.float32)
    g = np.exp(-0.5 * ((xs - center) / max(1e-6, sigma)) ** 2)
    g /= (g.max() + 1e-9)
    return g

def moving_average_same_len(x: np.ndarray, win_samp: int) -> np.ndarray:
    # odd window, edge padded, "same length"
    w = int(max(1, round(win_samp)))
    if w % 2 == 0: w -= 1
    pad = w // 2
    k = np.ones(w, dtype=np.float32) / float(w)
    return np.convolve(np.pad(x, (pad, pad), mode="edge"), k, mode="valid").astype(np.float32)

def make_helpers_same_len(x_raw: np.ndarray, fs: float, win_ms: float) -> np.ndarray:
    """
    x_raw: (3, L) -> returns (3, L) helpers (40ms MA at native fs)
    No resampling, no interpolation — just a same-length MA window.
    """
    win_samp = max(1, int(round((win_ms / 1000.0) * fs)))
    h = np.zeros_like(x_raw, dtype=np.float32)
    for ch in range(min(3, x_raw.shape[0])):
        h[ch] = moving_average_same_len(x_raw[ch].astype(np.float32), win_samp)
    return h

# =========================
# Dataset
# =========================
class NpzLandmarksDataset(Dataset):
    def __init__(self, cache_dir: str, split: str, val_files: Optional[List[str]]):
        files = sorted(glob.glob(os.path.join(cache_dir, "*.npz")))
        if not files:
            raise RuntimeError(f"No NPZ found in {cache_dir}")
        # file-wise split using base_name
        bases = [os.path.basename(f).rsplit('_window_', 1)[0] for f in files]
        uniq  = sorted(list(set(bases)))
        rng = np.random.RandomState(cfg.random_seed)
        rng.shuffle(uniq)
        n_val = max(1, int(len(uniq) * cfg.val_split))
        if val_files is None:
            val_set = set(uniq[:n_val])
        else:
            val_set = set(val_files)
        if split == "train":
            self.files = [f for f, b in zip(files, bases) if b not in val_set]
        else:
            self.files = [f for f, b in zip(files, bases) if b in val_set]
        if not self.files:
            raise RuntimeError(f"No files in {split} split. Check cache and val_split.")
        print(f"[Dataset] {split}: {len(self.files)} windows")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx: int) -> Dict:
        # allow_pickle=True: some NPZ contain object arrays (e.g., names)
        z = np.load(self.files[idx], allow_pickle=True)
        with z:
            x_raw = z["x_raw"].astype(np.float32)               # (3, L)
            fs    = float(z["fs"])
            t0    = float(z["t0"])
            t1    = float(z["t1"])
            t_start = float(z["t_start"])
            t_end   = float(z["t_end"])
            L = int(z["length"])
            base = str(z.get("base_name", os.path.basename(self.files[idx])))

            # landmarks (idx)
            if "landmarks" in z.files:
                landmarks_idx = z["landmarks"].astype(int)
            elif "landmarks_idx" in z.files:
                landmarks_idx = z["landmarks_idx"].astype(int)
            else:
                # fallback if missing
                landmarks_idx = np.full((len(MARKS),), -1, dtype=np.int32)

            # heatmaps (regenerate if missing or zero)
            if "heatmaps" in z.files:
                heatmaps = z["heatmaps"].astype(np.float32)
                if heatmaps.sum() == 0.0 or heatmaps.shape[0] != len(MARKS) or heatmaps.shape[1] != L:
                    heatmaps = self._make_heatmaps(L, landmarks_idx)
            else:
                heatmaps = self._make_heatmaps(L, landmarks_idx)

        # helpers (same length)
        helpers = make_helpers_same_len(x_raw, fs, cfg.helper_win_ms)  # (3, L)

        # build input: [raw_elec, raw_opt, raw_ref, helper_elec, helper_opt, helper_ref]
        x_in = np.concatenate([x_raw, helpers], axis=0).astype(np.float32)  # (6, L)

        # z-score per-channel (robust-ish)
        x_norm = x_in.copy()
        med = np.median(x_norm, axis=1, keepdims=True)
        std = np.std(x_norm, axis=1, keepdims=True) + 1e-6
        x_norm = (x_norm - med) / std

        return {
            "x": torch.from_numpy(x_norm),          # (6, L)
            "x_raw": torch.from_numpy(x_raw),       # (3, L)
            "y": torch.from_numpy(heatmaps),        # (7, L)
            "landmarks": torch.from_numpy(landmarks_idx),  # (7,)
            "fs": fs,
            "t0": t0, "t1": t1, "t_start": t_start, "t_end": t_end,
            "length": L, "file": self.files[idx], "base_name": base
        }

    @staticmethod
    def _make_heatmaps(L: int, landmarks_idx: np.ndarray) -> np.ndarray:
        h = np.zeros((len(MARKS), L), dtype=np.float32)
        for i, c in enumerate(landmarks_idx):
            c = int(c)
            if c >= 0:
                h[i] = gauss_heatmap(L, c, cfg.sigma_samples)
        return h

def collate(batch):
    # Pad to max length in batch
    maxL = max(b["length"] for b in batch)
    B = len(batch)
    x   = torch.zeros(B, 6, maxL, dtype=torch.float32)
    xr  = torch.zeros(B, 3, maxL, dtype=torch.float32)
    y   = torch.zeros(B, len(MARKS), maxL, dtype=torch.float32)
    msk = torch.zeros(B, 1, maxL, dtype=torch.float32)

    fs_list, t0_list, t1_list, ts_list, te_list, L_list, file_list, base_list, lm_list = [], [], [], [], [], [], [], [], []

    for i, b in enumerate(batch):
        L = b["length"]
        x[i, :, :L]  = b["x"]
        xr[i, :, :L] = b["x_raw"]
        y[i, :, :L]  = b["y"]
        msk[i, 0, :L] = 1.0

        fs_list.append(b["fs"]); t0_list.append(b["t0"]); t1_list.append(b["t1"])
        ts_list.append(b["t_start"]); te_list.append(b["t_end"])
        L_list.append(L); file_list.append(b["file"]); base_list.append(b["base_name"])
        lm_list.append(b["landmarks"].numpy())

    return {
        "x": x, "x_raw": xr, "y": y, "mask": msk,
        "fs": np.array(fs_list), "t0": np.array(t0_list), "t1": np.array(t1_list),
        "t_start": np.array(ts_list), "t_end": np.array(te_list),
        "lengths": np.array(L_list), "files": file_list, "base_names": base_list,
        "landmarks": np.stack(lm_list, axis=0)
    }

# =========================
# Model
# =========================
class ResBlock(nn.Module):
    def __init__(self, ch: int, dilation: int):
        super().__init__()
        p = dilation
        self.c1 = nn.Conv1d(ch, ch, 3, padding=p, dilation=dilation)
        self.n1 = nn.GroupNorm(min(8, ch), ch)
        self.c2 = nn.Conv1d(ch, ch, 3, padding=p, dilation=dilation)
        self.n2 = nn.GroupNorm(min(8, ch), ch)
        self.d = nn.Dropout(0.15)
    def forward(self, x):
        y = F.gelu(self.n1(self.c1(x)))
        y = self.d(y)
        y = self.n2(self.c2(y))
        return F.gelu(x + y)

class LandmarkNet(nn.Module):
    def __init__(self, in_ch=6, base=64, dilations=(1,2,4,8,16,32), n_marks=7):
        super().__init__()
        self.stem = nn.Conv1d(in_ch, base, 1)
        self.blocks = nn.ModuleList([ResBlock(base, d) for d in dilations])
        self.head = nn.Sequential(
            nn.Conv1d(base, base, 3, padding=1),
            nn.GroupNorm(8, base),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Conv1d(base, n_marks, 1)
        )
    def forward(self, x):
        h = self.stem(x)
        for b in self.blocks:
            h = b(h)
        return self.head(h)  # (B, 7, T)

# =========================
# Train / Val
# =========================
def masked_bce(logits, targets, mask):
    loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
    loss = (loss * mask).sum()
    denom = (mask.sum() * logits.shape[1]) + 1e-9
    return loss / denom

def run_epoch(model, loader, opt=None):
    train = opt is not None
    model.train(mode=train)
    tot, n = 0.0, 0
    pbar = tqdm(loader, desc="Train" if train else "Val", leave=False)
    for b in pbar:
        x = b["x"].to(cfg.device)
        y = b["y"].to(cfg.device)
        m = b["mask"].to(cfg.device)
        if train: opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = masked_bce(logits, y, m)
        if train:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        tot += float(loss.item()); n += 1
        pbar.set_postfix(loss=f"{loss.item():.4f}")
    return tot / max(1, n)

@torch.no_grad()
def eval_mae(model, loader):
    model.eval()
    errs = []
    pbar = tqdm(loader, desc="MAE", leave=False)
    for b in pbar:
        x = b["x"].to(cfg.device)
        logits = model(x)
        probs = torch.sigmoid(logits).cpu().numpy()  # (B,7,T)
        Ls = b["lengths"]; fs = b["fs"]; tr = b["landmarks"]
        for i in range(probs.shape[0]):
            L = int(Ls[i]); fsi = float(fs[i])
            for j in range(len(MARKS)):
                pi = int(np.argmax(probs[i, j, :L]))
                ti = int(tr[i, j])
                if ti >= 0 and probs[i, j, pi] >= cfg.peak_thr:
                    errs.append(abs(pi - ti) * 1000.0 / fsi)
    return np.mean(errs) if errs else float('nan')

class EarlyStop:
    def __init__(self, patience=5, min_epochs=5, min_delta=1e-4):
        self.patience = patience; self.min_epochs = min_epochs; self.min_delta = min_delta
        self.best = None; self.counter = 0; self.epoch_best = 0
    def step(self, epoch, val_loss):
        if self.best is None or val_loss < self.best - self.min_delta:
            self.best = val_loss; self.counter = 0; self.epoch_best = epoch
            return False, True
        if epoch >= self.min_epochs:
            self.counter += 1
            if self.counter >= self.patience:
                return True, False
        return False, False

# =========================
# CSV writer
# =========================
@torch.no_grad()
def write_predictions_csv(model, loader, path_csv: str):
    model.eval()
    rows = []
    pbar = tqdm(loader, desc="Predict/CSV", leave=False)
    for b in pbar:
        x = b["x"].to(cfg.device)
        logits = model(x)
        probs = torch.sigmoid(logits).cpu().numpy()
        xr   = b["x_raw"].numpy()
        Ls   = b["lengths"]; fs = b["fs"]; t0 = b["t0"]
        ts = b["t_start"]; te = b["t_end"]
        lm_true = b["landmarks"]
        base = b["base_names"]; files = b["files"]

        for i in range(probs.shape[0]):
            L = int(Ls[i]); fsi = float(fs[i]); t0i = float(t0[i])
            row_meta = {
                "base_name": base[i],
                "file": files[i],
                "t_start_true": float(ts[i]),
                "t_end_true": float(te[i]),
            }
            for j, name in enumerate(MARKS):
                # true
                t_idx = int(lm_true[i, j])
                t_true = (t0i + t_idx / fsi) if t_idx >= 0 else np.nan

                # pred
                pidx = int(np.argmax(probs[i, j, :L]))
                conf = float(probs[i, j, pidx])
                t_pred = t0i + pidx / fsi
                err_ms = (t_pred - t_true) * 1000.0 if np.isfinite(t_true) else np.nan

                # predicted signal value at appropriate channel
                ch = MARK_TO_CHANNEL[name]
                val_pred = float(xr[i, ch, pidx])

                # stash
                row_meta[f"{name}_time_true"] = t_true
                row_meta[f"{name}_time_pred"] = t_pred
                row_meta[f"{name}_err_ms"]    = err_ms
                row_meta[f"{name}_conf"]      = conf
                row_meta[f"{name}_val_pred"]  = val_pred
            rows.append(row_meta)

    df = pd.DataFrame(rows)
    df.to_csv(path_csv, index=False)
    print(f"[Saved] {path_csv}")
    return df

# =========================
# Main
# =========================
def main():
    os.makedirs(cfg.out_dir, exist_ok=True)
    all_npz = glob.glob(os.path.join(cfg.cache_dir, "*.npz"))
    if not all_npz:
        raise SystemExit(f"No NPZ files in {cfg.cache_dir}")

    # Build splits (file-wise)
    bases = sorted({os.path.basename(f).rsplit('_window_', 1)[0] for f in all_npz})
    np.random.seed(cfg.random_seed)
    np.random.shuffle(bases)
    n_val = max(1, int(len(bases) * cfg.val_split))
    val_files = bases[:n_val]

    train_ds = NpzLandmarksDataset(cfg.cache_dir, "train", val_files)
    val_ds   = NpzLandmarksDataset(cfg.cache_dir, "val",   val_files)

    # FIXED: removed stray 'c' and wrap onto one line
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=cfg.num_workers, collate_fn=collate, drop_last=False)
    val_loader   = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                              num_workers=cfg.num_workers, collate_fn=collate, drop_last=False)

    # Model
    model = LandmarkNet(in_ch=6, base=64, dilations=(1,2,4,8,16,32), n_marks=len(MARKS)).to(cfg.device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] Params: {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=3)
    stopper = EarlyStop(cfg.early_stop_patience, cfg.min_epochs)

    best_path = os.path.join(cfg.out_dir, "event_landmarks_best.pt")
    last_path = os.path.join(cfg.out_dir, "event_landmarks_last.pt")

    best_val = float("inf")
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, train_loader, opt)
        vl = run_epoch(model, val_loader, opt=None)
        mae = eval_mae(model, val_loader)
        old_lr = opt.param_groups[0]["lr"]
        sched.step(vl)
        new_lr = opt.param_groups[0]["lr"]
        if new_lr != old_lr:
            print(f"  LR: {old_lr:.2e} -> {new_lr:.2e}")

        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "val_loss": vl,
        }, last_path)

        improved = vl < best_val
        if improved:
            best_val = vl
            torch.save({"epoch": epoch, "model": model.state_dict()}, best_path)
        print(f"Epoch {epoch:03d}/{cfg.epochs} | Train {tr:.4f} | Val {vl:.4f} | MAE {mae:.1f} ms | LR {new_lr:.2e} | {time.time()-t0:.1f}s" + ("  ✓ new best" if improved else ""))

        stop, _ = stopper.step(epoch, vl)
        if stop:
            print(f"Early stopping at epoch {epoch} (best val {best_val:.4f})")
            break

    # Load best and write CSV on validation set
    ckpt = torch.load(best_path, map_location=cfg.device)
    model.load_state_dict(ckpt["model"])
    csv_path = os.path.join(cfg.out_dir, "landmarks_val_actual_vs_pred.csv")
    _ = write_predictions_csv(model, val_loader, csv_path)
    print(f"[Done] Best: {best_path}  |  Last: {last_path}")

if __name__ == "__main__":
    main()
