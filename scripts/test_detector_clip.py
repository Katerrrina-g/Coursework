"""Тест устойчивого к артефактам детектора R-зубцов."""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy.signal import butter, sosfiltfilt, find_peaks
from scipy.ndimage import uniform_filter1d, maximum_filter1d

ROOT=Path(__file__).resolve().parents[1]
df=pd.read_csv(ROOT/"data"/"raw"/"2024-10-10 15-58-01 018 rcms.csv",encoding="latin-1").rename(columns={"ECG_V":"ECG"})
t=df.TIME_s.to_numpy(); fs=200.; x=df.ECG.to_numpy()

def detect(x,fs,clip_q=99.5,thr_frac=.10):
    sos=butter(3,[8.,30.],"bandpass",fs=fs,output="sos"); bp=sosfiltfilt(sos,x)
    d=np.diff(bp,prepend=bp[0]); integ=uniform_filter1d(d*d,size=int(.12*fs))
    cap=np.percentile(integ,clip_q) if clip_q else integ.max()
    ic=np.minimum(integ,cap)
    lm=maximum_filter1d(ic,size=int(5*fs))
    thr=thr_frac*lm+.02*np.median(ic)
    cand,_=find_peaks(ic,height=thr,distance=int(.25*fs))
    w=int(.06*fs); ref=[]
    for p in cand:
        a,b=max(0,p-w),min(len(x),p+w+1); ref.append(a+int(np.argmax(np.abs(bp[a:b]))))
    keep=[]
    for p in ref:
        if not keep or p-keep[-1]>int(.30*fs): keep.append(p)
        elif integ[p]>integ[keep[-1]]: keep[-1]=p
    return np.array(keep), bp, integ, ic, thr

for clip in [None, 99.9, 99.5, 99.0]:
    peaks,bp,integ,ic,thr=detect(x,fs,clip,.10)
    rr=np.diff(peaks)/fs
    out=(rr>1.3)|(rr<.55)
    print(f"clip={clip}: n={len(peaks)} medianHR={60/np.median(rr):.2f} outliers={out.sum()} maxRR={rr.max():.2f}")
    if clip==99.5:
        for i in np.where(out)[0]:
            print(f"   RR={rr[i]:.3f} t={t[peaks[i]]:.1f}->{t[peaks[i+1]]:.1f}")

peaks,bp,integ,ic,thr=detect(x,fs,99.5,.10)
np.save(ROOT/"results"/"processed_data"/"detector_test_peaks.npy",peaks)
for a,b in [(495,510),(2253,2278)]:
    m=(t>=a)&(t<=b); mm=(t[peaks]>=a)&(t[peaks]<=b)
    fig,ax=plt.subplots(2,1,figsize=(14,7),sharex=True)
    ax[0].plot(t[m],x[m],lw=1.2,color="tab:green"); ax[0].plot(t[peaks][mm],x[peaks][mm],"rv",ms=6)
    ax[0].set_ylabel("ECG, В"); ax[0].set_title(f"clip 99.5%, {a}–{b} с, {mm.sum()} пиков")
    ax[1].plot(t[m],ic[m],lw=.7,color="tab:red"); ax[1].plot(t[peaks][mm],ic[peaks][mm],"rv",ms=5)
    ax[1].plot(t[m],thr[m],lw=.5,color="k"); ax[1].set_ylabel("integ (clipped)"); ax[1].set_xlabel("Время, с")
    fig.tight_layout(); fig.savefig(ROOT/f"results/figures/11_detector_clip_{a}_{b}.png"); plt.close(fig)
