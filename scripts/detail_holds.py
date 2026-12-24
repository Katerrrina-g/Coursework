"""Детальный просмотр окрестностей предполагаемых задержек дыхания."""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy.signal import butter, sosfiltfilt

ROOT=Path(__file__).resolve().parents[1]
CSV=ROOT/"data"/"raw"/"2024-10-10 15-58-01 018 rcms.csv"
OUT=ROOT/"results"/"figures"
df=pd.read_csv(CSV,encoding="latin-1").rename(columns={
    "RHEO_1_m?é":"RHEO_1","BASE_1_?é":"BASE_1","ECG_V":"ECG"})
t=df["TIME_s"].to_numpy(); fs=200.
for a,b in [(1750,1880),(1930,2060),(3200,3330),(0,150),(430,560),(1450,1560)]:
    m=(t>=a)&(t<=b)
    fig,axes=plt.subplots(3,1,figsize=(15,8),sharex=True)
    axes[0].plot(t[m],df["RHEO_1"].to_numpy()[m],lw=.8,color="tab:blue"); axes[0].set_ylabel("RHEO, мОм")
    axes[1].plot(t[m],df["BASE_1"].to_numpy()[m],lw=.8,color="tab:orange"); axes[1].set_ylabel("BASE_1, Ом")
    axes[2].plot(t[m],df["ECG"].to_numpy()[m],lw=.6,color="tab:green"); axes[2].set_ylabel("ECG, В")
    axes[2].set_xlabel("Время, с")
    fig.suptitle(f"Фрагмент {a}–{b} с")
    fig.tight_layout(); fig.savefig(OUT/f"06_detail_{a}_{b}.png"); plt.close(fig)
print("done")
