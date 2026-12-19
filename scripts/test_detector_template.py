"""Прототип детектора R с шаблонной корреляцией и поиском пропусков."""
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
t=df.TIME_s.to_numpy(); fs=200.; ecg=df.ECG.to_numpy()

def detect(ecg,fs):
    sos=butter(3,[8.,30.],"bandpass",fs=fs,output="sos"); bp=sosfiltfilt(sos,ecg)
    d=np.diff(bp,prepend=bp[0]); integ=uniform_filter1d(d*d,size=int(.12*fs))
    cap=np.percentile(integ,99.5); ic=np.minimum(integ,cap)
    lm=maximum_filter1d(ic,size=int(5*fs))
    thr=.10*lm+.02*np.median(ic)
    cand,_=find_peaks(ic,height=thr,distance=int(.25*fs))
    w=int(.06*fs); ref=[]
    for p in cand:
        a,b=max(0,p-w),min(len(ecg),p+w+1)
        ref.append(a+int(np.argmax(np.abs(bp[a:b]))))
    ref=np.array(ref)
    # windows for template
    tw=int(.12*fs)
    ok=ref[(ref>tw)&(ref<len(ecg)-tw)]
    W=np.stack([bp[p-tw:p+tw] for p in ok])
    W=W-W.mean(axis=1,keepdims=True)
    W=W/(np.linalg.norm(W,axis=1,keepdims=True)+1e-12)
    template=np.median(W,axis=0)
    template=template/(np.linalg.norm(template)+1e-12)
    corr=W@template
    # per-candidate corr array
    corr_all=np.full(len(ref),np.nan)
    idx_ok=np.where((ref>tw)&(ref<len(ecg)-tw))[0]
    corr_all[idx_ok]=corr
    # remove low corr
    keep_idx=np.where(~np.isnan(corr_all)&(corr_all>=.35))[0]
    # refractory 0.4s, keep highest corr
    keep=[]
    for i in keep_idx:
        p=ref[i]
        if not keep or p-ref[keep[-1]]>int(.40*fs): keep.append(i)
        elif corr_all[i]>corr_all[keep[-1]]: keep[-1]=i
    peaks=ref[keep]; corrs=corr_all[keep]
    # searchback for RR > 1.6 median
    rr=np.diff(peaks); med=np.median(rr)
    add=[]
    for i in range(len(peaks)-1):
        if rr[i] > 1.6*med:
            a=peaks[i]+int(.3*fs); b=peaks[i+1]-int(.3*fs)
            if b<=a: continue
            seg=ic[a:b]
            lm2=maximum_filter1d(seg,size=int(1.5*fs))
            thr2=.05*lm2+.02*np.median(seg)
            cs,_=find_peaks(seg,height=thr2,distance=int(.25*fs))
            best=None
            for c in cs:
                pp=a+c
                a2,b2=max(0,pp-tw),min(len(ecg),pp+tw)
                x=bp[a2:b2]
                if len(x)!=2*tw: continue
                x=x-x.mean(); x=x/(np.linalg.norm(x)+1e-12)
                cc=float(x@template)
                if cc>=.55 and (best is None or cc>best[1]):
                    best=(pp,cc)
            if best: add.append(best)
    if add:
        peaks=np.sort(np.concatenate([peaks,np.array([p for p,_ in add])]))
        corrs=np.concatenate([corrs,np.array([c for _,c in add])])
        order=np.argsort(peaks); peaks=peaks[order]; corrs=corrs[order]
    return peaks, corrs, bp, ic, thr, template

peaks,corrs,bp,ic,thr,template=detect(ecg,fs)
rr=np.diff(peaks)/fs
print("n",len(peaks),"median HR",60/np.median(rr),"RR range",rr.min(),rr.max())
print("corr q",np.percentile(corrs,[0,1,5,25,50,75,95,99,100]))
out=np.where((rr>1.3)|(rr<.55))[0]
print("RR outliers",len(out))
for i in out: print(f"  {t[peaks[i]]:.1f}->{t[peaks[i+1]]:.1f} RR={rr[i]:.3f} corr={corrs[i]:.2f}/{corrs[i+1]:.2f}")
# artifact 2266
for p in peaks[(t[peaks]>2265.5)&(t[peaks]<2266.6)]:
    print("peak",t[p],"corr",corrs[np.where(peaks==p)[0][0]],"amp",ecg[p])
# plot template and corr hist
fig,ax=plt.subplots(1,3,figsize=(16,4))
ax[0].plot(np.arange(-int(.12*fs),int(.12*fs))/fs,template,lw=1.5); ax[0].set_title("Шаблон R"); ax[0].set_xlabel("с")
ax[1].hist(corrs,bins=80); ax[1].set_title("Корреляция с шаблоном"); ax[1].set_xlabel("r")
ax[2].plot(t[peaks],60/rr[0]*0+0,".",ms=2) if False else None
ax[2].plot(t[peaks[1:]],60/rr,".",ms=2); ax[2].set_ylim(40,100); ax[2].set_title("ЧСС"); ax[2].set_xlabel("с")
fig.tight_layout(); fig.savefig(ROOT/"results/figures/13_detector_template.png"); plt.close(fig)
# zoom 2265-2267
a,b=2265.4,2267.4; m=(t>=a)&(t<=b); mm=(t[peaks]>=a)&(t[peaks]<=b)
fig,ax=plt.subplots(2,1,figsize=(14,6),sharex=True)
ax[0].plot(t[m],ecg[m],lw=1.4,color="tab:green"); ax[0].plot(t[peaks][mm],ecg[peaks][mm],"rv",ms=6)
ax[0].set_ylabel("ECG, В"); ax[0].set_title("Детекция около артефакта 2266 с")
ax[1].plot(t[m],ic[m],lw=1,color="tab:red"); ax[1].plot(t[peaks][mm],ic[peaks][mm],"rv",ms=5)
ax[1].set_ylabel("integ"); ax[1].set_xlabel("с")
fig.tight_layout(); fig.savefig(ROOT/"results/figures/13_detector_2266.png"); plt.close(fig)
# random windows QA
rng=np.random.default_rng(2)
starts=rng.uniform(10,t[-1]-25,size=6)
fig,axes=plt.subplots(3,2,figsize=(16,10))
for ax,a in zip(axes.ravel(),starts):
    m=(t>=a)&(t<=a+15); mm=(t[peaks]>=a)&(t[peaks]<=a+15)
    ax.plot(t[m],ecg[m],lw=.8,color="tab:green"); ax.plot(t[peaks][mm],ecg[peaks][mm],"rv",ms=4)
    ax.set_title(f"{a:.0f} с"); ax.grid(alpha=.2)
fig.suptitle("Случайные окна: проверка R-пиков")
fig.tight_layout(); fig.savefig(ROOT/"results/figures/13_detector_random.png"); plt.close(fig)
