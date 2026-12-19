"""Улучшенное определение B/X по сглаженной производной."""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy.signal import butter, sosfiltfilt, find_peaks, savgol_filter
from scipy.ndimage import uniform_filter1d, maximum_filter1d

ROOT=Path(__file__).resolve().parents[1]
df=pd.read_csv(ROOT/"data"/"raw"/"2024-10-10 15-58-01 018 rcms.csv",encoding="latin-1").rename(columns={
    "RHEO_1_m?é":"RHEO_1","BASE_1_?é":"BASE_1","ECG_V":"ECG"})
t=df.TIME_s.to_numpy(); fs=200.; ecg=df.ECG.to_numpy(); rheo=df.RHEO_1.to_numpy(); base=df.BASE_1.to_numpy()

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

rheo_f=sosfiltfilt(butter(3,.55,"highpass",fs=fs,output="sos"),rheo)
rheo_f=sosfiltfilt(butter(3,20.,"lowpass",fs=fs,output="sos"),rheo_f)
rheo_s=savgol_filter(rheo_f,int(.12*fs)//2*2+1,3)
drdt=savgol_filter(rheo_f,int(.15*fs)//2*2+1,3,deriv=1,delta=1/fs)
base_f=sosfiltfilt(butter(3,2.,"lowpass",fs=fs,output="sos"),base)

def find_B(dseg, k, p):
    # search backwards from negative peak k to p-0.05 for last + -> - crossing
    lo=max(p-int(.05*fs),0)
    # find negative peak index within [p+0.05,k]
    a=p+int(.05*fs)
    if a>=k: return None
    nk=a+int(np.argmin(dseg[a:k+1]))
    # scan backward for crossing
    for j in range(nk, max(lo+1,nk-int(.25*fs)), -1):
        if dseg[j-1] > 0 and dseg[j] <= 0:
            return j
    return None

rows=[]
for i in range(1,len(peaks)-1):
    p=peaks[i]; pn=peaks[i+1]; rr=(pn-p)/fs
    a=p+int(.10*fs); b=p+int(.42*fs)
    k=a+int(np.argmin(rheo_s[a:b]))
    B=find_B(drdt,k,p)
    if B is None:
        lo=p-int(.05*fs); B=lo+int(np.argmax(rheo_s[lo:k]))
    te=(k-B)/fs
    dmax=-np.min(drdt[B:k+1])
    z0=np.median(base_f[p:pn])
    rho=135.; L=25.
    sv=rho*L**2/z0**2*dmax/1000*te  # drdt in mOhm/s -> Ohm/s
    amp=(rheo_s[B]-rheo_s[k])/1000
    sv_amp=rho*L**2/z0**2*amp
    rows.append(dict(i=i,t_r=t[p],rr=rr,hr=60/rr,z0=z0,te=te,dmax=dmax/1000,
                     b_off=(B-p)/fs,k_off=(k-p)/fs,amp=amp,sv=sv,sv_amp=sv_amp))
cyc=pd.DataFrame(rows)
print(cyc[["rr","hr","z0","te","dmax","amp","sv","sv_amp"]].describe().T.to_string())
print("\nte q:",np.percentile(cyc.te,[0,1,5,25,50,75,95,99,100]))
print("dmax q:",np.percentile(cyc.dmax,[0,1,5,25,50,75,95,99,100]))
print("corr te-rr:",np.corrcoef(cyc.te,cyc.rr)[0,1])
print("corr te-hr:",np.corrcoef(cyc.te,cyc.hr)[0,1])
print("b_off q:",np.percentile(cyc.b_off,[0,5,50,95,100]))
print("k_off q:",np.percentile(cyc.k_off,[0,5,50,95,100]))
q=cyc[(cyc.rr>.5)&(cyc.rr<1.6)&(cyc.te>.10)&(cyc.te<.40)&(cyc.dmax>.05)&(cyc.dmax<3)&(cyc.z0>15)&(cyc.z0<30)]
print("quality",len(q),"of",len(cyc))
print(q[["rr","hr","z0","te","dmax","sv","sv_amp"]].describe().T.to_string())

fig,ax=plt.subplots(2,3,figsize=(16,8))
ax[0,0].hist(cyc.te,bins=100); ax[0,0].set_title("te, с")
ax[0,1].hist(cyc.dmax,bins=100); ax[0,1].set_title("max|dZ/dt|, Ом/с")
ax[0,2].hist(cyc.sv,bins=100); ax[0,2].set_title("SV (L=25 см), мл")
ax[1,0].scatter(cyc.hr,cyc.te,s=2); ax[1,0].set_xlabel("HR"); ax[1,0].set_ylabel("te")
ax[1,1].scatter(cyc.te,cyc.sv,s=2); ax[1,1].set_xlabel("te"); ax[1,1].set_ylabel("SV")
ax[1,2].scatter(cyc.sv,cyc.sv_amp,s=2); ax[1,2].set_xlabel("SV Kubicek"); ax[1,2].set_ylabel("SV amp")
for a in ax.ravel(): a.grid(alpha=.25)
fig.tight_layout(); fig.savefig(ROOT/"results/figures/09_improved_kubicek.png"); plt.close(fig)
