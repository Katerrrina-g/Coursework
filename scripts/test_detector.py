"""Тестирование детектора R-зубцов на разных участках."""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, find_peaks
from scipy.ndimage import uniform_filter1d, median_filter

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "raw" / "2024-10-10 15-58-01 018 rcms.csv"
OUT = ROOT / "results" / "figures"
df = pd.read_csv(CSV, encoding="latin-1").rename(columns={
    "RHEO_1_m?é": "RHEO_1", "BASE_1_?é": "BASE_1", "ECG_V": "ECG"})
t = df["TIME_s"].to_numpy(); fs = 200.0
ecg = df["ECG"].to_numpy()

def pan_tompkins(x, fs):
    sos = butter(3, [8.0, 30.0], "bandpass", fs=fs, output="sos")
    bp = sosfiltfilt(sos, x)
    d = np.diff(bp, prepend=bp[0])
    sq = d * d
    win = max(3, int(0.12 * fs))
    integ = uniform_filter1d(sq, size=win)
    # adaptive local threshold: fraction of local 95th percentile in 5 s
    k = int(5 * fs)
    local = uniform_filter1d(integ, size=k)
    # local mean is not enough; use rolling max via maximum_filter? use percentile approx
    from scipy.ndimage import maximum_filter1d
    localmax = maximum_filter1d(integ, size=k)
    thr = 0.12 * localmax + 0.02 * np.median(integ)
    cand, _ = find_peaks(integ, height=thr, distance=int(0.25*fs))
    # refine on bp max in +-60 ms
    w = int(0.06 * fs)
    refined = []
    for p in cand:
        a, b = max(0, p-w), min(len(x), p+w+1)
        refined.append(a + int(np.argmax(np.abs(bp[a:b]))))
    refined = np.array(refined)
    # refractory cleanup
    keep = []
    for p in refined:
        if not keep or p - keep[-1] > int(0.30*fs):
            keep.append(p)
        elif integ[p] > integ[keep[-1]]:
            keep[-1] = p
    return np.array(keep), bp, integ, thr

peaks, bp, integ, thr = pan_tompkins(ecg, fs)
rr = np.diff(peaks)/fs
print("n=", len(peaks), "median RR=%.3f median HR=%.1f" % (np.median(rr), 60/np.median(rr)))
print("RR quantiles:", np.percentile(rr, [1,5,25,50,75,95,99]))
print("fraction RR<0.45:", np.mean(rr<0.45), "RR>1.5:", np.mean(rr>1.5))

# per-minute median HR to see structure
mins = np.floor(t[peaks[1:]]/60).astype(int)
hr = 60/rr
s = pd.Series(hr).groupby(mins).median()
print(s.to_string())

for a, b in [(600, 612), (0, 12), (1800, 1812), (3300, 3312), (3450, 3470)]:
    m = (t >= a) & (t <= b)
    mm = (t[peaks] >= a) & (t[peaks] <= b)
    fig, ax = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
    ax[0].plot(t[m], ecg[m], lw=1, color="tab:green")
    ax[0].plot(t[peaks][mm], ecg[peaks][mm], "rv", ms=6)
    ax[0].set_ylabel("ECG, В"); ax[0].set_title(f"Детектор R: {a}–{b} с, найдено {mm.sum()}")
    ax[1].plot(t[m], bp[m], lw=.8, color="tab:blue")
    ax[1].plot(t[peaks][mm], bp[peaks][mm], "rv", ms=5)
    ax[1].set_ylabel("ECG 8–30 Гц")
    ax[2].plot(t[m], integ[m], lw=.8, color="tab:red")
    ax[2].plot(t[peaks][mm], integ[peaks][mm], "rv", ms=5)
    ax[2].set_ylabel("интеграл квадрата")
    ax[2].set_xlabel("Время, с")
    fig.tight_layout(); fig.savefig(OUT / f"02_detector_test_{a}_{b}.png"); plt.close(fig)

# focus 20 s around 600 with RR labels
a, b = 596, 620
m = (t >= a) & (t <= b); mm = (t[peaks] >= a) & (t[peaks] <= b)
fig, ax = plt.subplots(figsize=(16, 4.5))
ax.plot(t[m], ecg[m], lw=1.2, color="tab:green")
ax.plot(t[peaks][mm], ecg[peaks][mm], "rv", ms=7)
for p in peaks[mm]:
    ax.annotate(f"{t[p]:.2f}", (t[p], ecg[p]), textcoords="offset points", xytext=(0, 8),
                fontsize=7, rotation=90, ha="center")
ax.set_xlabel("Время, с"); ax.set_ylabel("ECG, В")
ax.set_title("Проверка R-пиков (Pan–Tompkins, 8–30 Гц)")
fig.tight_layout(); fig.savefig(OUT / "02_detector_600_620.png"); plt.close(fig)
