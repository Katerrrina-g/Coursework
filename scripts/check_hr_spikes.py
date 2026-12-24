"""Проверка подозрительных всплесков ЧСС (возможные T-волны)."""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd

ROOT=Path(__file__).resolve().parents[1]
df=pd.read_csv(ROOT/"data/raw/2024-10-10 15-58-01 018 rcms.csv",encoding="latin-1")
t=df.TIME_s.to_numpy(); ecg=df.iloc[:,3].to_numpy()
peaks=pd.read_csv(ROOT/"results/tables/r_peaks.csv")
for a,b in [(835,875),(3595,3635),(55,80)]:
    m=(t>=a)&(t<=b); pm=(peaks.time_s>=a)&(peaks.time_s<=b)
    fig,ax=plt.subplots(figsize=(15,4))
    ax.plot(t[m],ecg[m]*1000,lw=1,color="tab:green")
    ax.plot(peaks.loc[pm,"time_s"],ecg[peaks.loc[pm,"sample_index"].astype(int)]*1000,"rv",ms=6)
    for _,r in peaks.loc[pm].iterrows():
        ax.annotate(f"{r['rr_prev_s']:.2f}",(r["time_s"],ecg[int(r['sample_index'])]*1000),
                    textcoords="offset points",xytext=(0,7),ha="center",fontsize=7)
    ax.set_xlabel("Время, с"); ax.set_ylabel("ECG, мВ"); ax.set_title(f"ECG {a}-{b} с; подписи — RR от предыдущего")
    fig.tight_layout(); fig.savefig(ROOT/f"results/figures/exploration/20_hr_spike_{a}_{b}.png"); plt.close(fig)
print("saved")
