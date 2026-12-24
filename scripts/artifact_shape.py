"""Морфология артефакта 2266 с и ложного пика."""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy.signal import butter, sosfiltfilt, find_peaks, peak_widths
from scipy.ndimage import uniform_filter1d, maximum_filter1d

ROOT=Path(__file__).resolve().parents[1]
df=pd.read_csv(ROOT/"data"/"raw"/"2024-10-10 15-58-01 018 rcms.csv",encoding="latin-1").rename(columns={"ECG_V":"ECG"})
t=df.TIME_s.to_numpy(); fs=200.; x=df.ECG.to_numpy()
sos=butter(3,[8.,30.],"bandpass",fs=fs,output="sos"); bp=sosfiltfilt(sos,x)
a,b=2265.4,2267.4; m=(t>=a)&(t<=b)
fig,ax=plt.subplots(2,1,figsize=(14,6),sharex=True)
ax[0].plot(t[m],x[m],lw=1.5,color="tab:green",marker=".",ms=2)
ax[0].set_ylabel("ECG, В"); ax[0].set_title("Артефакт 2266 с")
ax[1].plot(t[m],bp[m],lw=1.2,color="tab:blue",marker=".",ms=2); ax[1].set_ylabel("8–30 Гц")
ax[1].set_xlabel("Время, с")
for tt in [2265.9,2266.0,2266.3,2266.8]:
    for aa in ax: aa.axvline(tt,color="r",ls=":",lw=.8)
fig.tight_layout(); fig.savefig(ROOT/"results/figures/12_artifact_2266.png"); plt.close(fig)
# widths around peaks
w=peak_widths(bp,[int(2266.0*fs),int(2266.8*fs)],rel_height=.5)
print("widths samples:",w[0],"-> s",w[0]/fs)
