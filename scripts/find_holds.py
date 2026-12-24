"""Автоматический поиск участков задержки дыхания по амплитуде дыхательной волны."""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.ndimage import uniform_filter1d

ROOT=Path(__file__).resolve().parents[1]
CSV=ROOT/"data"/"raw"/"2024-10-10 15-58-01 018 rcms.csv"
OUT=ROOT/"results"/"figures"
df=pd.read_csv(CSV,encoding="latin-1").rename(columns={
    "RHEO_1_m?é":"RHEO_1","BASE_1_?é":"BASE_1","ECG_V":"ECG"})
t=df["TIME_s"].to_numpy(); fs=200.
rheo=df["RHEO_1"].to_numpy(); base=df["BASE_1"].to_numpy()

sos=butter(3,[.08,.6],"bandpass",fs=fs,output="sos")
resp=sosfiltfilt(sos,rheo)
# 5-s rolling std on uniform 0.25 s grid, robust
step=int(.25*fs); n=int(5*fs)
xs=[]; ys=[]
for i in range(0,len(rheo)-n,step):
    seg=resp[i:i+n]
    xs.append(t[i+n//2]); ys.append(np.std(seg))
xs=np.array(xs); ys=np.array(ys)

# threshold: 15 mOhm (held breath has ~3; normal breathing 50-100)
thr=15.0
flat=ys<thr
# group consecutive flat samples into segments
segments=[]; i=0
while i<len(flat):
    if flat[i]:
        j=i
        while j<len(flat) and flat[j]: j+=1
        segments.append((xs[i],xs[j-1],ys[i:j].mean()))
        i=j
    else: i+=1
print("flat candidate segments (5-s std < %.1f mOhm):"%thr)
for s in segments:
    print("  %.1f - %.1f s (%.1f s), mean std %.2f"%(s[0],s[1],s[1]-s[0],s[2]))

fig,axes=plt.subplots(4,1,figsize=(18,13),sharex=True)
axes[0].plot(t[::100],rheo[::100],lw=.4,color="tab:blue"); axes[0].set_ylabel("RHEO, мОм")
axes[1].plot(xs,ys,lw=.8,color="tab:cyan"); axes[1].axhline(thr,color="r",ls="--",label="порог")
axes[1].set_ylabel("σ RHEO 0.08–0.6 Гц,\n5 с"); axes[1].legend()
axes[2].plot(t[::100],base[::100],lw=.5,color="tab:orange"); axes[2].set_ylabel("BASE_1, Ом")
axes[3].plot(xs,ys,lw=.8,color="tab:cyan"); axes[3].set_ylim(0,40); axes[3].set_ylabel("σ (увеличено)")
for s in segments:
    for ax in axes:
        ax.axvspan(s[0],s[1],color="red",alpha=.15)
axes[3].set_xlabel("Время, с")
fig.suptitle("Кандидаты на задержку дыхания (красные полосы)")
fig.tight_layout(); fig.savefig(OUT/"07_flat_segments.png"); plt.close(fig)

# Zoom each candidate segment +/- 40 s
for k,(a,b,amp) in enumerate(segments):
    if b-a < 5: continue
    lo=max(0,a-40); hi=min(t[-1],b+40); m=(t>=lo)&(t<=hi)
    fig,axes=plt.subplots(3,1,figsize=(15,8),sharex=True)
    axes[0].plot(t[m],rheo[m],lw=.8); axes[0].set_ylabel("RHEO, мОм")
    axes[1].plot(t[m],base[m],lw=.8,color="tab:orange"); axes[1].set_ylabel("BASE_1, Ом")
    axes[2].plot(t[m],df["ECG"].to_numpy()[m],lw=.6,color="tab:green"); axes[2].set_ylabel("ECG, В")
    axes[2].set_xlabel("Время, с")
    for ax in axes:
        ax.axvspan(a,b,color="red",alpha=.12)
    fig.suptitle(f"Кандидат {k}: {a:.1f}–{b:.1f} с")
    fig.tight_layout(); fig.savefig(OUT/f"07_candidate_{k}_{a:.0f}_{b:.0f}.png"); plt.close(fig)
