#Prediction GUI

import os
import sys
import warnings
from typing import Tuple, Dict

# ---------------- GUI imports ----------------
try:
    import tkinter as tk
    from tkinter import filedialog, messagebox
    HAS_TK = True
except Exception:
    HAS_TK = False

warnings.filterwarnings("ignore")

# ---------------- Processing config (match training) ----------------
BESSEL_ORDER   = 6
LPF_HZ         = 100.0
TARGET_FS      = 5000.0       
PAD_S          = 0.5         
HELPER_WIN_MS  = 40.0         

# ABF channel mapping
CH_ELEC   = 0
CH_OPT    = 2
CH_OPTREF = 3

# Landmark set (order must match training)
MARKS = [
    "opt_base", "opt_plateau", "opt_end",
    "elec_entry_base", "elec_entry_peak", "elec_exit_peak", "elec_exit_base",
]
MARK_TO_CHANNEL = {
    "opt_base": 1, "opt_plateau": 1, "opt_end": 1,
    "elec_entry_base": 0, "elec_entry_peak": 0, "elec_exit_peak": 0, "elec_exit_base": 0,
}

# ---------------- Lazy loader ----------------
class Lazy:
    _np = _pd = _sig = _torch = _nn = _F = _tqdm = _pyabf = None
    @property
    def np(self):
        if self._np is None: import numpy as np; self._np = np
        return self._np
    @property
    def pd(self):
        if self._pd is None: import pandas as pd; self._pd = pd
        return self._pd
    @property
    def signal(self):
        if self._sig is None: from scipy import signal; self._sig = signal
        return self._sig
    @property
    def torch(self):
        if self._torch is None: import torch; self._torch = torch
        return self._torch
    @property
    def nn(self):
        if self._nn is None: import torch.nn as nn; self._nn = nn
        return self._nn
    @property
    def F(self):
        if self._F is None: import torch.nn.functional as F; self._F = F
        return self._F
    @property
    def tqdm(self):
        if self._tqdm is None:
            try:
                from tqdm.auto import tqdm
            except Exception:
                def tqdm(x, **k): return x
            self._tqdm = tqdm
        return self._tqdm
    @property
    def pyabf(self):
        if self._pyabf is None: import pyabf; self._pyabf = pyabf
        return self._pyabf
    @property
    def device(self):
        return "cuda" if self.torch.cuda.is_available() else "cpu"

L = Lazy()

# ---------------- Model ----------------
def get_model_class():
    class ResBlock(L.nn.Module):
        def __init__(self, ch:int, dilation:int):
            super().__init__()
            p = dilation
            self.c1 = L.nn.Conv1d(ch, ch, 3, padding=p, dilation=dilation)
            self.n1 = L.nn.GroupNorm(min(8, ch), ch)
            self.c2 = L.nn.Conv1d(ch, ch, 3, padding=p, dilation=dilation)
            self.n2 = L.nn.GroupNorm(min(8, ch), ch)
            self.d  = L.nn.Dropout(0.15)
        def forward(self, x):
            y = L.F.gelu(self.n1(self.c1(x)))
            y = self.d(y)
            y = self.n2(self.c2(y))
            return L.F.gelu(x + y)

    class LandmarkNet(L.nn.Module):
        def __init__(self, in_ch=6, base=64, dil=(1,2,4,8,16,32), n_marks=7):
            super().__init__()
            self.stem = L.nn.Conv1d(in_ch, base, 1)
            self.blocks = L.nn.ModuleList([ResBlock(base, d) for d in dil])
            self.head = L.nn.Sequential(
                L.nn.Conv1d(base, base, 3, padding=1),
                L.nn.GroupNorm(8, base),
                L.nn.GELU(),
                L.nn.Dropout(0.15),
                L.nn.Conv1d(base, n_marks, 1),
            )
        def forward(self, x):
            h = self.stem(x)
            for b in self.blocks: h = b(h)
            return self.head(h)
    return LandmarkNet

def load_model_checkpoint(model_path: str, device: str):
    from torch.serialization import add_safe_globals
    # allow NumPy scalar unpickling if present
    try:
        add_safe_globals([L.np._core.multiarray.scalar])
    except Exception:
        pass

    ckpt = None
    # robust load attempts
    for weights_only in (True, False, None):
        try:
            if weights_only is None:
                ckpt = L.torch.load(model_path, map_location=device)
            else:
                ckpt = L.torch.load(model_path, map_location=device, weights_only=weights_only)
            print(f"✓ Loaded checkpoint (weights_only={weights_only})")
            break
        except Exception as e:
            last_e = e
    if ckpt is None:
        raise RuntimeError(f"Failed to load checkpoint: {last_e}")

    # extract state dict
    state = ckpt.get("model", ckpt.get("model_state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt

    # infer input channels from stem.weight
    in_ch = 6
    for k, v in state.items():
        if k.endswith("stem.weight"):
            in_ch = int(v.shape[1]); break
    print(f"  Model expects in_ch={in_ch}")

    Net = get_model_class()
    model = Net(in_ch=in_ch, base=64, dil=(1,2,4,8,16,32), n_marks=len(MARKS)).to(device)

    # load weights
    try:
        model.load_state_dict(state, strict=True)
    except Exception:
        model.load_state_dict(state, strict=False)
    model.eval()
    return model, in_ch

# ---------------- Signal helpers ----------------
def design_sos(order, cutoff_hz, fs):
    if cutoff_hz is None: return None
    try:
        return L.signal.butter(order, cutoff_hz, btype='low', output='sos', fs=fs)
    except Exception:
        wn = float(cutoff_hz)/(fs*0.5)
        return L.signal.butter(order, wn, btype='low', output='sos')

def filt_same(x, sos):
    x = L.np.asarray(x, dtype=L.np.float32)
    if sos is None or len(x) < 8: return x
    try:
        return L.signal.sosfiltfilt(sos, x).astype(L.np.float32)
    except Exception:
        y = L.signal.sosfilt(sos, x)
        y = L.signal.sosfilt(sos, y[::-1])[::-1]
        return y.astype(L.np.float32)

def decimate_stride(x, fs_in, target_fs):
    d = max(1, int(round(float(fs_in)/float(target_fs))))
    return x[::d].astype(L.np.float32), float(fs_in/d)

def moving_average_same_len(x, win_samp:int):
    w = int(max(1, round(win_samp)))
    if w % 2 == 0: w -= 1
    pad = w//2
    k = L.np.ones(w, dtype=L.np.float32)/float(w)
    return L.np.convolve(L.np.pad(x, (pad, pad), mode="edge"), k, mode="valid").astype(L.np.float32)

def make_helpers_same_len(x3, fs: float, win_ms: float):
    win = max(1, int(round((win_ms/1000.0)*fs)))
    h = L.np.zeros_like(x3, dtype=L.np.float32)
    for ch in range(min(3, x3.shape[0])):
        h[ch] = moving_average_same_len(x3[ch], win)
    return h

def zscore_channels(x):
    med = L.np.median(x, axis=1, keepdims=True)
    std = L.np.std(x, axis=1, keepdims=True) + 1e-6
    return (x - med)/std

# ---------------- ABF I/O ----------------
def load_abf_and_fs(path):
    A = L.pyabf.ABF(path)
    if hasattr(A, "dataRate") and A.dataRate:
        fs = float(A.dataRate)
    elif hasattr(A, "dataSecPerPoint"):
        fs = 1.0/float(A.dataSecPerPoint)
    else:
        fs = 50000.0
    return A, fs

def exact_cut(A, fs, t0, t1, ch):
    A.setSweep(0, channel=ch)
    y = A.sweepY
    n = len(y)
    i0 = max(0, min(int(round(t0*fs)), n-1))
    i1 = max(i0+16, min(int(round(t1*fs)), n))
    return L.np.asarray(y[i0:i1], dtype=L.np.float32)

def cut_window_3ch(A, fs, t_start, t_end):
    t0 = max(0.0, float(t_start) - PAD_S)
    t1 = float(t_end) + PAD_S
    e = exact_cut(A, fs, t0, t1, CH_ELEC)
    o = exact_cut(A, fs, t0, t1, CH_OPT)
    r = exact_cut(A, fs, t0, t1, CH_OPTREF)
    Lmin = min(len(e), len(o), len(r))
    return L.np.stack([e[:Lmin], o[:Lmin], r[:Lmin]], axis=0), t0, t1

# ---------------- Table I/O ----------------
def read_window_table(path: str):
    if path.lower().endswith(".csv"):
        df = L.pd.read_csv(path)
    else:
        df = L.pd.read_excel(path)
    low = {c.lower().strip(): c for c in df.columns}
    if "window_start" in low and "window_end" in low:
        return df, low["window_start"], low["window_end"]
    if "event_start (s)" in low and "event_end (s)" in low:
        return df, low["event_start (s)"], low["event_end (s)"]
    raise ValueError("Sheet must have ['window_start','window_end'] OR ['event_start (s)','event_end (s)'].")

# ---------------- Predict one window ----------------
def predict_window(model, in_ch: int, x3_native, fs_native: float, t0: float) -> Dict[str, float]:
    with L.torch.no_grad():
        # LPF + stride decimate to TARGET_FS
        sos = design_sos(BESSEL_ORDER, LPF_HZ, fs_native)
        e = filt_same(x3_native[0], sos)
        o = filt_same(x3_native[1], sos)
        r = filt_same(x3_native[2], sos)
        e, fs_out = decimate_stride(e, fs_native, TARGET_FS)
        o, _      = decimate_stride(o, fs_native, TARGET_FS)
        r, _      = decimate_stride(r, fs_native, TARGET_FS)
        Lmin = min(len(e), len(o), len(r))
        e, o, r = e[:Lmin], o[:Lmin], r[:Lmin]
        x3 = L.np.stack([e, o, r], axis=0)  # (3, L)

        # Build model input
        if in_ch == 6:
            helpers = make_helpers_same_len(x3, fs_out, HELPER_WIN_MS)  # (3, L)
            x_in = L.np.concatenate([x3, helpers], axis=0).astype(L.np.float32)  # (6, L)
        elif in_ch == 3:
            x_in = x3.astype(L.np.float32)
        else:
            raise ValueError(f"Unsupported model in_ch={in_ch}")

        x_in = zscore_channels(x_in)
        logits = model(L.torch.from_numpy(x_in).unsqueeze(0).to(L.device))
        probs = L.torch.sigmoid(logits).cpu().numpy()[0]  # (7, L)

        out = {}
        for j, name in enumerate(MARKS):
            pidx = int(L.np.argmax(probs[j, :Lmin]))
            t_pred = t0 + pidx / fs_out
            ch = MARK_TO_CHANNEL[name]
            val = float(x3[ch, pidx])
            out[f"{name}_idx"]  = pidx
            out[f"{name}_time"] = t_pred
            out[f"{name}_val"]  = val

        # ref base/step values at optical times on ref channel
        ref_base_idx = int(out["opt_base_idx"])
        ref_step_idx = int(out["opt_plateau_idx"])
        out["RefBase (V)"] = float(x3[2, min(ref_base_idx, Lmin-1)])
        out["RefStep (V)"] = float(x3[2, min(ref_step_idx, Lmin-1)])

        # Also return event start/end predicted (opt_base / opt_end)
        out["event_start_pred (s)"] = out["opt_base_time"]
        out["event_end_pred (s)"]   = out["opt_end_time"]
        return out

# ---------------- Core run ----------------
def run_inference(model_path: str, abf_path: str, table_path: str) -> str:
    print("[Load] model / abf / table")
    model, in_ch = load_model_checkpoint(model_path, L.device)
    A, fs_native = load_abf_and_fs(abf_path)
    df_in, s_col, e_col = read_window_table(table_path)
    print(f"  ABF fs={fs_native:.0f} Hz | windows={len(df_in)}")

    # Collect rows for the minimal output sheet
    rows = []
    it = L.tqdm(range(len(df_in)), desc="Predicting")
    for i in it:
        try:
            t_start = float(df_in.loc[i, s_col])
            t_end   = float(df_in.loc[i, e_col])
        except Exception:
            continue

        x3, w_t0, w_t1 = cut_window_3ch(A, fs_native, t_start, t_end)
        pred = predict_window(model, in_ch, x3, fs_native, w_t0)

        rows.append({
            "file": os.path.basename(abf_path),
            "event_start_pred (s)": pred["event_start_pred (s)"],
            "event_end_pred (s)":   pred["event_end_pred (s)"],
            "Base (V)":             pred["opt_base_val"],
            "Step (V)":             pred["opt_plateau_val"],
            "RefBase (V)":          pred["RefBase (V)"],
            "RefStep (V)":          pred["RefStep (V)"],
            "entry Base (pA)":      pred["elec_entry_base_val"],
            "entry Peak (pA)":      pred["elec_entry_peak_val"],
            "exit Peak (pA)":       pred["elec_exit_peak_val"],
            "exit Base (pA)":       pred["elec_exit_base_val"],
            "entry_base_t":         pred["elec_entry_base_time"],
            "entry_peak_t":         pred["elec_entry_peak_time"],
            "exit_peak_t":          pred["elec_exit_peak_time"],
            "exit_base_t":          pred["elec_exit_base_time"],
        })

    out_df = L.pd.DataFrame(rows, columns=[
        "file",
        "event_start_pred (s)", "event_end_pred (s)",
        "Base (V)", "Step (V)", "RefBase (V)", "RefStep (V)",
        "entry Base (pA)", "entry Peak (pA)", "exit Peak (pA)", "exit Base (pA)",
        "entry_base_t", "entry_peak_t", "exit_peak_t", "exit_base_t",
    ])

    root, ext = os.path.splitext(table_path)
    out_path = root + "_predicted_minimal" + (".xlsx" if ext.lower() != ".csv" else ".csv")
    if out_path.lower().endswith(".csv"):
        out_df.to_csv(out_path, index=False)
    else:
        with L.pd.ExcelWriter(out_path, engine="openpyxl") as xw:
            out_df.to_excel(xw, index=False)
    print(f"[Saved] {out_path}")
    return out_path

# ---------------- GUI helpers ----------------
def pick_files_gui():
    root = tk.Tk(); root.withdraw()
    model = filedialog.askopenfilename(title="Select trained model (.pt)",
                                       filetypes=[("PyTorch checkpoint", "*.pt"), ("All files", "*.*")])
    if not model: return None
    abf = filedialog.askopenfilename(title="Select ABF file",
                                     filetypes=[("ABF files", "*.abf"), ("All files", "*.*")])
    if not abf: return None
    table = filedialog.askopenfilename(title="Select window table (CSV/XLSX)",
                                       filetypes=[("Spreadsheets", "*.xlsx;*.xls;*.csv"),
                                                  ("CSV", "*.csv"),
                                                  ("Excel", "*.xlsx;*.xls"),
                                                  ("All files", "*.*")])
    if not table: return None
    root.destroy()
    return model, abf, table

def gui_main():
    if not HAS_TK:
        print("Tkinter not available. Use CLI:\n  python infer_landmarks_minimal_gui.py model.pt file.abf table.xlsx")
        return
    files = pick_files_gui()
    if not files:
        print("Cancelled.")
        return
    model, abf, table = files
    try:
        out = run_inference(model, abf, table)
        tk.Tk().withdraw()
        messagebox.showinfo("Done", f"Saved:\n{out}")
    except Exception as e:
        import traceback
        traceback.print_exc()
        tk.Tk().withdraw()
        messagebox.showerror("Error", str(e))

# ---------------- Entry ----------------
if __name__ == "__main__":
    if len(sys.argv) == 4:
        _, m, a, t = sys.argv
        run_inference(m, a, t)
    else:
        gui_main()
