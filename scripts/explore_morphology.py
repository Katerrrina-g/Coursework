"""Углублённое исследование морфологии: дыхание vs пульс."""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, find_peaks, welch

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "raw" / "2024-10-10 15-58-01 018 rcms.csv"
OUT = ROOT / "results" / "figures"

df = pd.read_csv(CSV, encoding="latin-1").rename(columns={
    "RHEO_1_m?é": "RHEO_1", "BASE_1_?é": "BASE_1", "ECG_V": "ECG"})
t = df["TIME_s"].to_numpy(); fs = 200.0
ecg = df["ECG"].to_numpy(); rheo = df["RHEO_1"].to_numpy(); base = df["BASE_1"].to_numpy()

plt.rcParams.update({"figure.dpi": 110, "font.size": 9, "axes.grid": True, "grid.alpha": .25})

# 4-second examples with breathing + pulse separated
sos_lp = butter(3, 0.8, "lowpass", fs=fs, output="sos")
sos_hp = butter(3, [1.0, 15.0], "bandpass", fs=fs, output="sos")
resp_rheo = sosfiltfilt(sos_lp, rheo)
pulse_rheo = sosfiltfilt(sos_hp, rheo)
for k, a in enumerate([2.0, 600.0, 1800.0, 3000.0, 3600.0]):
    b = a + 8
    m = (t >= a) & (t < b)
    fig, axes = plt.subplots(4, 1, figsize=(14, 9), sharex=True)
    axes[0].plot(t[m], rheo[m], color="tab:blue", lw=1)
    axes[0].plot(t[m], resp_rheo[m], color="tab:purple", lw=1, label="RHEO <0.8 Гц")
    axes[0].set_ylabel("мОм"); axes[0].legend(loc="upper right", fontsize=8)
    axes[0].set_title(f"{a:.0f}–{b:.0f} с: исходный RHEO_1 и его медленная составляющая")
    axes[1].plot(t[m], pulse_rheo[m], color="tab:red", lw=1)
    axes[1].set_ylabel("RHEO 1–15 Гц, мОм")
    axes[2].plot(t[m], ecg[m], color="tab:green", lw=1)
    axes[2].set_ylabel("ECG, В")
    axes[3].plot(t[m], base[m], color="tab:orange", lw=1)
    axes[3].set_ylabel("BASE_1, Ом"); axes[3].set_xlabel("Время, с")
    fig.tight_layout()
    fig.savefig(OUT / f"01_morphology_{a:.0f}s.png")
    plt.close(fig)

# spectrum focused
fig, ax = plt.subplots(figsize=(12, 5))
for x, lab in [(rheo, "RHEO_1"), (base, "BASE_1"), (ecg, "ECG")]:
    f, p = welch(x - x.mean(), fs=fs, nperseg=4096, noverlap=2048)
    ax.semilogy(f, p, lw=.8, label=lab)
ax.set_xlim(0, 5); ax.set_xlabel("Гц"); ax.set_ylabel("PSD")
ax.set_title("Спектры (окно 20.5 с), виден дыхательный пик ~0.3 Гц и кардиальный ~1.3 Гц")
ax.legend(); fig.tight_layout(); fig.savefig(OUT / "01_spectra_zoom.png"); plt.close(fig)

# R peaks on whole record (simple) to study HR and alignment
sos_ecg = butter(3, [5.0, 30.0], "bandpass", fs=fs, output="sos")
ecg_bp = sosfiltfilt(sos_ecg, ecg)
# normalize by rolling robust scale
from scipy.ndimage import uniform_filter1d
env = np.sqrt(uniform_filter1d(ecg_bp**2, size=int(fs*2)))
thr = 0.35 * env
peaks, props = find_peaks(ecg_bp, height=thr, distance=int(0.3*fs))
print("R peaks:", len(peaks), "HR mean:", 60/np.mean(np.diff(peaks)/fs))
rr = np.diff(peaks) / fs
hr = 60 / rr
fig, ax = plt.subplots(figsize=(16, 4))
ax.plot(t[peaks[1:]], hr, ".", ms=2)
ax.set_ylim(40, 140); ax.set_xlabel("Время, с"); ax.set_ylabel("ЧСС, уд/мин")
ax.set_title("ЧСС по простому детектору R-пиков (вся запись)")
fig.tight_layout(); fig.savefig(OUT / "01_hr_overview.png"); plt.close(fig)

# relation pulse -> R peak: average waveform around R
pre, post = int(.4*fs), int(.7*fs)
valid = peaks[(peaks > pre) & (peaks < len(t)-post)]
seg = np.stack([pulse_rheo[p-pre:p+post] for p in valid])
seg -= seg[:, :pre].mean(axis=1, keepdims=True)
tt = (np.arange(-pre, post))/fs
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(tt, seg.mean(axis=0), color="tab:red")
ax.axvline(0, color="k", ls="--", label="R-пик")
ax.set_xlabel("Время относительно R, с"); ax.set_ylabel("RHEO 1–15 Гц, мОм")
ax.set_title(f"Усреднённый кардиогенный реографический сигнал (n={len(valid)})")
ax.legend(); fig.tight_layout(); fig.savefig(OUT / "01_rheo_ensemble.png"); plt.close(fig)

# respiratory phase from base and rheo lowpass
resp_base = sosfiltfilt(sos_lp, base)
resp_base = resp_base - resp_base.mean()
fig, axes = plt.subplots(2, 1, figsize=(16, 6), sharex=True)
axes[0].plot(t[::100], resp_base[::100], lw=.5, color="tab:orange")
axes[0].set_ylabel("BASE_1 <0.8 Гц, Ом")
axes[1].plot(t[::100], resp_rheo[::100], lw=.5, color="tab:blue")
axes[1].set_ylabel("RHEO_1 <0.8 Гц, мОм"); axes[1].set_xlabel("Время, с")
for ax in axes: ax.set_xlim(0, t[-1])
fig.suptitle("Дыхательные колебания: BASE_1 и RHEO_1 (низкие частоты)")
fig.tight_layout(); fig.savefig(OUT / "01_resp_full.png"); plt.close(fig)

np.savez(ROOT / "results" / "processed_data" / "explore_cache.npz",
         t=t, ecg=ecg, rheo=rheo, base=base, peaks=peaks, pulse_rheo=pulse_rheo)
print("saved")
