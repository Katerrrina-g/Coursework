"""Первичное исследование исходной записи (без изменения CSV).

Скрипт читает данные, печатает паспорт записи и строит обзорные графики.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "raw" / "2024-10-10 15-58-01 018 rcms.csv"
OUT = ROOT / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 160,
    "font.size": 9,
    "axes.grid": True,
    "grid.alpha": 0.25,
})

print(f"file: {CSV}")
print(f"size: {CSV.stat().st_size / 1e6:.1f} MB")

df = pd.read_csv(CSV, encoding="latin-1")
df = df.rename(columns={
    "RHEO_1_m?é": "RHEO_1_mOhm",
    "BASE_1_?é": "BASE_1_Ohm",
    "RHEO_2_m?é": "RHEO_2_mOhm",
    "BASE_2_?é": "BASE_2_Ohm",
    "QS_1_?é": "QS_1",
    "QS_2_?é": "QS_2",
})
print("shape:", df.shape)
print("columns:", list(df.columns))
print(df.head(3).to_string())

t = df["TIME_s"].to_numpy()
fs = 1.0 / np.median(np.diff(t))
print(f"duration: {t[-1]:.3f} s = {t[-1]/60:.2f} min; fs={fs:.3f} Hz; dt={1000/fs:.1f} ms")
print("\nchannel stats:")
print(df.describe().T.to_string())

# ---- overview -----------------------------------------------------------
step = max(1, len(df) // 12000)
fig, axes = plt.subplots(4, 1, figsize=(16, 10), sharex=True)
ax = axes[0]
ax.plot(t[::step], df["RHEO_1_mOhm"].to_numpy()[::step], lw=0.5, color="tab:blue")
ax.set_ylabel("RHEO_1, мОм")
ax.set_title("Обзор исходной записи (прорежено для отображения)")
ax2 = axes[1]
ax2.plot(t[::step], df["BASE_1_Ohm"].to_numpy()[::step], lw=0.5, color="tab:orange")
ax2.set_ylabel("BASE_1, Ом")
ax3 = axes[2]
ax3.plot(t[::step], df["ECG_V"].to_numpy()[::step], lw=0.5, color="tab:green")
ax3.set_ylabel("ECG_V, В")
ax4 = axes[3]
ax4.plot(t[::step], df["RHEO_2_mOhm"].to_numpy()[::step], lw=0.5, color="tab:red")
ax4.set_ylabel("RHEO_2, мОм")
ax4.set_xlabel("Время, с")
fig.tight_layout()
fig.savefig(OUT / "00_raw_overview.png")
plt.close(fig)

# ---- zoom windows -------------------------------------------------------
windows = [(0, 20), (60, 80), (600, 620), (1800, 1820), (3600, 3620)]
for k, (a, b) in enumerate(windows):
    m = (t >= a) & (t <= b)
    fig, axes = plt.subplots(3, 1, figsize=(15, 8), sharex=True)
    axes[0].plot(t[m], df["RHEO_1_mOhm"].to_numpy()[m], lw=1, color="tab:blue")
    axes[0].set_ylabel("RHEO_1, мОм")
    axes[0].set_title(f"Фрагмент {a}–{b} с")
    axes[1].plot(t[m], df["BASE_1_Ohm"].to_numpy()[m], lw=1, color="tab:orange")
    axes[1].set_ylabel("BASE_1, Ом")
    axes[2].plot(t[m], df["ECG_V"].to_numpy()[m], lw=1, color="tab:green")
    axes[2].set_ylabel("ECG_V, В")
    axes[2].set_xlabel("Время, с")
    fig.tight_layout()
    fig.savefig(OUT / f"00_raw_zoom_{k}_{a}_{b}s.png")
    plt.close(fig)

# ---- spectra ------------------------------------------------------------
from scipy.signal import welch
fig, ax = plt.subplots(figsize=(10, 4))
for col, label in [("RHEO_1_mOhm", "RHEO_1"), ("BASE_1_Ohm", "BASE_1"), ("ECG_V", "ECG_V")]:
    x = df[col].to_numpy(dtype=float)
    x = x - x.mean()
    f, pxx = welch(x, fs=fs, nperseg=int(fs * 60))
    ax.semilogy(f, pxx, lw=0.8, label=label)
ax.set_xlim(0, 5)
ax.set_xlabel("Частота, Гц")
ax.set_ylabel("Спектральная плотность мощности")
ax.set_title("Спектры исходных сигналов (окно 60 с)")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "00_raw_spectra.png")
plt.close(fig)

# ---- breathing envelope from BASE_1 ------------------------------------
# медленное дыхание видно в BASE_1; DC-составляющая ~20 Ом
from scipy.signal import butter, sosfiltfilt
sos = butter(3, [0.05, 0.7], btype="bandpass", fs=fs, output="sos")
resp = sosfiltfilt(sos, df["BASE_1_Ohm"].to_numpy())
fig, ax = plt.subplots(figsize=(16, 4))
ax.plot(t[::step], resp[::step], lw=0.6, color="tab:purple")
ax.set_xlabel("Время, с")
ax.set_ylabel("BASE_1 (0.05–0.7 Гц), Ом")
ax.set_title("Дыхательная составляющая базового импеданса")
fig.tight_layout()
fig.savefig(OUT / "00_respiratory_envelope_base1.png")
plt.close(fig)

# minute-wise signal features to locate protocol sections
minute = np.floor(t / 60).astype(int)
feat = pd.DataFrame({
    "minute": minute,
    "rheo_std": df["RHEO_1_mOhm"].to_numpy(),
    "base": df["BASE_1_Ohm"].to_numpy(),
    "ecg_std": df["ECG_V"].to_numpy(),
}).groupby("minute").agg(
    rheo_std=("rheo_std", "std"),
    base_mean=("base", "mean"),
    base_std=("base", "std"),
    ecg_std=("ecg_std", "std"),
)
feat.to_csv(ROOT / "results" / "tables" / "explore_minute_features.csv", encoding="utf-8-sig")
print("\nminute features head/tail:")
print(feat.head(10).to_string())
print(feat.tail(10).to_string())
print("\nsaved figures to", OUT)
