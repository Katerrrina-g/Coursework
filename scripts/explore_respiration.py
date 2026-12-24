"""Поиск дыхательных состояний по амплитуде дыхательной волны и ЧСС."""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy.signal import butter, sosfiltfilt, find_peaks
from scipy.ndimage import uniform_filter1d, maximum_filter1d

ROOT=Path(__file__).resolve().parents[1]
CSV=ROOT/"data"/"raw"/"2024-10-10 15-58-01 018 rcms.csv"
OUT=ROOT/"results"/"figures"
df=pd.read_csv(CSV,encoding="latin-1").rename(columns={
    "RHEO_1_m?é":"RHEO_1","BASE_1_?é":"BASE_1","ECG_V":"ECG"})
t=df["TIME_s"].to_numpy(); fs=200.
ecg=df["ECG"].to_numpy(); rheo=df["RHEO_1"].to_numpy(); base=df["BASE_1"].to_numpy()

def detect_r(x,fs):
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
rr=np.diff(peaks)/fs; hr=60/rr; tm=(t[peaks[1:]]+t[peaks[:-1]])/2

# bandpass respiration 0.08-0.6 Hz
sosb=butter(3,[.08,.6],"bandpass",fs=fs,output="sos")
resp_r=sosfiltfilt(sosb,rheo); resp_b=sosfiltfilt(sosb,base)
# rolling amplitude (std) 20 s
win=20
def rolling_std(x, fs, win):
    n=int(win*fs); m=uniform_filter1d(x,size=n); m2=uniform_filter1d(x*x,size=n)
    return np.sqrt(np.maximum(m2-m*m,0))
amp_r=rolling_std(resp_r,fs,win); amp_b=rolling_std(resp_b,fs,win)

# rolling HR median 20 s (evaluate on uniform grid)
grid=np.arange(0,t[-1],1.0)
hr_grid=np.full_like(grid,np.nan)
for i,g in enumerate(grid):
    m=(tm>=g-10)&(tm<=g+10)
    if m.sum()>=3: hr_grid[i]=np.median(hr[m])

fig,axes=plt.subplots(5,1,figsize=(18,14),sharex=True)
step=100
axes[0].plot(t[::step],rheo[::step],lw=.4,color="tab:blue"); axes[0].set_ylabel("RHEO, мОм")
axes[1].plot(t[::step],resp_r[::step],lw=.6,color="tab:cyan"); axes[1].set_ylabel("RHEO 0.08–0.6 Гц")
axes[2].plot(t[::step],resp_b[::step],lw=.6,color="tab:orange"); axes[2].set_ylabel("BASE 0.08–0.6 Гц, Ом")
grid_idx = np.clip((grid * fs).astype(int), 0, len(t) - 1)
axes[3].plot(grid, amp_r[grid_idx], lw=.8, color="tab:cyan", label="RHEO")
axes[3].plot(grid, amp_b[grid_idx] * 1000, lw=.8, color="tab:orange", label="BASE×1000")
axes[3].set_ylabel("σ дыхания, 20 с"); axes[3].legend()
axes[4].plot(grid,hr_grid,lw=.8,color="tab:red"); axes[4].set_ylabel("ЧСС, 20 с медиана")
axes[4].set_xlabel("Время, с"); axes[4].set_ylim(45,110)
fig.suptitle("Дыхательная амплитуда и ЧСС вдоль записи")
fig.tight_layout(); fig.savefig(OUT/"05_resp_hr_overview.png"); plt.close(fig)

# print segment table every 30 s
rows=[]
for g in np.arange(0,t[-1],30):
    m=(t>=g)&(t<g+30); mh=(tm>=g)&(tm<g+30)
    rows.append(dict(t0=g,t1=min(g+30,t[-1]),
        resp_amp_rheo=np.std(resp_r[m]), resp_pp_rheo=np.ptp(resp_r[m]),
        base_amp=np.std(resp_b[m]), hr=np.median(hr[mh]) if mh.sum() else np.nan,
        n_beats=mh.sum()))
seg=pd.DataFrame(rows)
seg.to_csv(ROOT/"results"/"tables"/"explore_resp_30s.csv",index=False,encoding="utf-8-sig")
print(seg.to_string(index=False, float_format=lambda x:f"{x:.2f}"))
