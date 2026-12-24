"""Точная проверка временного соотношения R-пик — реографическая волна."""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy.signal import butter, sosfiltfilt, find_peaks
from scipy.ndimage import uniform_filter1d, maximum_filter1d

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT/"data"/"raw"/"2024-10-10 15-58-01 018 rcms.csv"
OUT = ROOT/"results"/"figures"
df = pd.read_csv(CSV, encoding="latin-1").rename(columns={
    "RHEO_1_m?é":"RHEO_1","BASE_1_?é":"BASE_1","ECG_V":"ECG"})
t=df["TIME_s"].to_numpy(); fs=200.0
ecg=df["ECG"].to_numpy(); rheo=df["RHEO_1"].to_numpy(); base=df["BASE_1"].to_numpy()

def detect_r(x, fs):
    sos=butter(3,[8.,30.],"bandpass",fs=fs,output="sos"); bp=sosfiltfilt(sos,x)
    d=np.diff(bp,prepend=bp[0]); integ=uniform_filter1d(d*d,size=int(.12*fs))
    thr=.12*maximum_filter1d(integ,size=int(5*fs))+.02*np.median(integ)
    cand,_=find_peaks(integ,height=thr,distance=int(.25*fs))
    w=int(.06*fs); ref=[]
    for p in cand:
        a,b=max(0,p-w),min(len(x),p+w+1); ref.append(a+int(np.argmax(np.abs(bp[a:b]))))
    keep=[]
    for p in ref:
        if not keep or p-keep[-1]>int(.30*fs): keep.append(p)
        elif integ[p]>integ[keep[-1]]: keep[-1]=p
    return np.array(keep)

peaks=detect_r(ecg,fs)
sos_lp=butter(3,.6,"lowpass",fs=fs,output="sos")
resp=sosfiltfilt(sos_lp,rheo)
card=rheo-resp

# exact 8-beat window
p0=peaks[(t[peaks]>600)&(t[peaks]<601)][0]
idx=np.arange(p0-int(.5*fs), p0+int(1.5*fs))
fig,axes=plt.subplots(3,1,figsize=(14,8),sharex=True)
axes[0].plot(t[idx],rheo[idx],color="tab:blue",lw=1.5); axes[0].plot(t[idx],resp[idx],color="tab:purple",lw=1)
axes[0].set_ylabel("RHEO, мОм"); axes[0].set_title(f"Один цикл около R={t[p0]:.3f} с")
axes[1].plot(t[idx],card[idx],color="tab:red",lw=1.5); axes[1].set_ylabel("ΔZ кардио, мОм")
axes[2].plot(t[idx],ecg[idx],color="tab:green",lw=1.5); axes[2].set_ylabel("ECG, В")
axes[2].set_xlabel("Время, с")
for ax in axes:
    ax.axvline(t[p0],color="k",ls="--",lw=.8)
    for pp in peaks[(peaks>idx[0])&(peaks<idx[-1])]:
        ax.axvline(t[pp],color="k",ls=":",lw=.5)
fig.tight_layout(); fig.savefig(OUT/"04_single_cycle_alignment.png"); plt.close(fig)

print("R times:", [round(t[p],3) for p in peaks[(t[peaks]>600)&(t[peaks]<608)]])
# for each R find extrema of card in 0..0.9 s
for p in peaks[(t[peaks]>600)&(t[peaks]<606)]:
    a=p; b=p+int(.9*fs)
    seg=card[a:b]
    imin=a+int(np.argmin(seg)); imax=a+int(np.argmax(seg))
    print(f"R={t[p]:.2f}  max={card[imax]:.1f} mOhm at {t[imax]-t[p]:.3f}s   min={card[imin]:.1f} mOhm at {t[imin]-t[p]:.3f}s")

# 20 s with raw+card+ecg all aligned
a=int(600*fs); b=int(620*fs)
fig,axes=plt.subplots(3,1,figsize=(16,9),sharex=True)
axes[0].plot(t[a:b],rheo[a:b],lw=1,color="tab:blue"); axes[0].set_ylabel("RHEO, мОм")
axes[1].plot(t[a:b],card[a:b],lw=1,color="tab:red"); axes[1].set_ylabel("ΔZ кардио, мОм")
axes[2].plot(t[a:b],ecg[a:b],lw=1,color="tab:green"); axes[2].set_ylabel("ECG, В")
for ax in axes:
    for pp in peaks[(peaks>=a)&(peaks<b)]:
        ax.axvline(t[pp],color="k",ls=":",lw=.4)
axes[2].set_xlabel("Время, с")
fig.tight_layout(); fig.savefig(OUT/"04_20s_alignment.png"); plt.close(fig)
