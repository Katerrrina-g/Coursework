"""Морфология реограммы после корректной детекции R-зубцов."""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, find_peaks
from scipy.ndimage import uniform_filter1d, maximum_filter1d

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "raw" / "2024-10-10 15-58-01 018 rcms.csv"
OUT = ROOT / "results" / "figures"
df = pd.read_csv(CSV, encoding="latin-1").rename(columns={
    "RHEO_1_m?é": "RHEO_1", "BASE_1_?é": "BASE_1", "ECG_V": "ECG"})
t = df["TIME_s"].to_numpy(); fs = 200.0
ecg = df["ECG"].to_numpy(); rheo = df["RHEO_1"].to_numpy(); base = df["BASE_1"].to_numpy()

def detect_r(x, fs):
    sos = butter(3, [8.0, 30.0], "bandpass", fs=fs, output="sos")
    bp = sosfiltfilt(sos, x)
    d = np.diff(bp, prepend=bp[0]); sq = d*d
    integ = uniform_filter1d(sq, size=max(3, int(0.12*fs)))
    localmax = maximum_filter1d(integ, size=int(5*fs))
    thr = 0.12*localmax + 0.02*np.median(integ)
    cand, _ = find_peaks(integ, height=thr, distance=int(0.25*fs))
    w = int(0.06*fs); refined=[]
    for p in cand:
        a,b=max(0,p-w),min(len(x),p+w+1)
        refined.append(a+int(np.argmax(np.abs(bp[a:b]))))
    keep=[]
    for p in refined:
        if not keep or p-keep[-1] > int(0.30*fs): keep.append(p)
        elif integ[p] > integ[keep[-1]]: keep[-1]=p
    return np.array(keep), bp

peaks, ecg_bp = detect_r(ecg, fs)
print("R peaks:", len(peaks), "median HR:", 60/np.median(np.diff(peaks)/fs))
rng = np.random.default_rng(0)
sel = peaks[(peaks > int(5*fs)) & (peaks < len(t)-int(2*fs))]
sel = rng.choice(sel, size=min(500, len(sel)), replace=False); sel.sort()

# remove respiratory baseline via low-pass 0.6 Hz
sos_lp = butter(3, 0.6, "lowpass", fs=fs, output="sos")
rheo_resp = sosfiltfilt(sos_lp, rheo)
rheo_card = rheo - rheo_resp
# bandpass variant
sos_bp = butter(3, [0.7, 15.0], "bandpass", fs=fs, output="sos")
rheo_bp = sosfiltfilt(sos_bp, rheo)

pre, post = int(0.5*fs), int(0.8*fs)
tt = np.arange(-pre, post)/fs
seg_raw = np.stack([rheo_resp[p-pre:p+post] for p in sel])
seg_card = np.stack([rheo_card[p-pre:p+post] for p in sel])
seg_bp = np.stack([rheo_bp[p-pre:p+post] for p in sel])
for arr in (seg_card, seg_bp):
    arr -= arr[:, :int(0.15*fs)].mean(axis=1, keepdims=True)

fig, axes = plt.subplots(2, 2, figsize=(14, 8))
ax = axes[0,0]
ax.plot(tt, seg_card.mean(axis=0), color="tab:blue", label="среднее")
ax.fill_between(tt, np.percentile(seg_card,25,axis=0), np.percentile(seg_card,75,axis=0), alpha=.25)
ax.axvline(0,color="k",ls="--"); ax.set_title("ΔZ: низкочастотный дрейф удалён (<0.6 Гц)")
ax.set_xlabel("с после R"); ax.set_ylabel("мОм"); ax.legend()
ax = axes[0,1]
ax.plot(tt, seg_bp.mean(axis=0), color="tab:red")
ax.fill_between(tt, np.percentile(seg_bp,25,axis=0), np.percentile(seg_bp,75,axis=0), alpha=.25, color="tab:red")
ax.axvline(0,color="k",ls="--"); ax.set_title("ΔZ: полосовой фильтр 0.7–15 Гц")
ax.set_xlabel("с после R"); ax.set_ylabel("мОм")
# individual examples
ax = axes[1,0]
for i in range(12):
    ax.plot(tt, seg_card[i], lw=.6, alpha=.7)
ax.axvline(0,color="k",ls="--"); ax.set_title("Отдельные кардиоциклы (ΔZ, дрейф удалён)")
ax.set_xlabel("с после R"); ax.set_ylabel("мОм")
ax = axes[1,1]
for i in range(12):
    ax.plot(tt, np.gradient(seg_card[i], 1/fs)*1000, lw=.6, alpha=.7)
ax.axvline(0,color="k",ls="--"); ax.set_title("dΔZ/dt отдельных циклов, мОм/с")
ax.set_xlabel("с после R"); ax.set_ylabel("мОм/с")
fig.tight_layout(); fig.savefig(OUT / "03_rheo_cardiac_ensemble.png"); plt.close(fig)

# a single 8 s segment: raw, respiration, cardiac, derivative
a = 600.0; m = (t>=a)&(t<a+8)
fig, axes = plt.subplots(5,1,figsize=(15,11),sharex=True)
axes[0].plot(t[m], rheo[m], color="tab:blue"); axes[0].set_ylabel("RHEO, мОм")
axes[1].plot(t[m], rheo_resp[m], color="tab:purple"); axes[1].set_ylabel("дыхание <0.6 Гц")
axes[2].plot(t[m], rheo_card[m], color="tab:red"); axes[2].set_ylabel("ΔZ кардио, мОм")
axes[3].plot(t[m], np.gradient(rheo_card, 1/fs)[m]*1000, color="tab:brown"); axes[3].set_ylabel("dZ/dt, мОм/с")
axes[4].plot(t[m], ecg[m], color="tab:green"); axes[4].set_ylabel("ECG, В"); axes[4].set_xlabel("Время, с")
for ax in axes: ax.axvline(t[peaks][np.argmin(np.abs(t[peaks]-a))], color="k", ls=":", lw=.8)
fig.suptitle(f"Один фрагмент {a:.0f}–{a+8:.0f} с: дыхательная и кардиальная составляющие")
fig.tight_layout(); fig.savefig(OUT / "03_single_beat_components.png"); plt.close(fig)

np.savez(ROOT/"results"/"processed_data"/"explore_cache2.npz", t=t, peaks=peaks,
         ecg_bp=ecg_bp, rheo=rheo, base=base)
print("saved")
