"""Прототип расчёта параметров Кубичека и проверки их правдоподобия."""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy.signal import butter, sosfiltfilt, find_peaks, savgol_filter
from scipy.ndimage import uniform_filter1d, maximum_filter1d

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT/"data"/"raw"/"2024-10-10 15-58-01 018 rcms.csv"
OUT = ROOT/"results"/"figures"; OUT.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(CSV, encoding="latin-1").rename(columns={
    "RHEO_1_m?é":"RHEO_1","BASE_1_?é":"BASE_1","ECG_V":"ECG"})
t = df.TIME_s.to_numpy(); fs = 200.0
ecg = df.ECG.to_numpy(); rheo = df.RHEO_1.to_numpy(); base = df.BASE_1.to_numpy()

def detect_r(x, fs):
    sos = butter(3, [8.,30.], "bandpass", fs=fs, output="sos"); bp = sosfiltfilt(sos, x)
    d = np.diff(bp, prepend=bp[0]); integ = uniform_filter1d(d*d, size=int(.12*fs))
    thr = .12*maximum_filter1d(integ, size=int(5*fs)) + .02*np.median(integ)
    cand, _ = find_peaks(integ, height=thr, distance=int(.25*fs))
    w = int(.06*fs); ref=[]
    for p in cand:
        a,b=max(0,p-w),min(len(x),p+w+1); ref.append(a+int(np.argmax(np.abs(bp[a:b]))))
    keep=[]
    for p in ref:
        if not keep or p-keep[-1] > int(.30*fs): keep.append(p)
        elif integ[p] > integ[keep[-1]]: keep[-1]=p
    return np.array(keep)

peaks = detect_r(ecg, fs)
print("beats", len(peaks), "median HR", 60/np.median(np.diff(peaks)/fs))

# filtered signals
sos_hp = butter(3, .55, "highpass", fs=fs, output="sos")
sos_lp = butter(3, 20., "lowpass", fs=fs, output="sos")
rheo_f = sosfiltfilt(sos_hp, rheo)
rheo_f = sosfiltfilt(sos_lp, rheo_f)
# smooth with savgol for extrema
rheo_s = savgol_filter(rheo_f, int(.10*fs)//2*2+1, 3)
base_f = sosfiltfilt(butter(3, 2.0, "lowpass", fs=fs, output="sos"), base)
# derivative, omega/s
drdt = savgol_filter(rheo_f, int(.08*fs)//2*2+1, 3, deriv=1, delta=1/fs)

rows=[]
for i in range(1, len(peaks)-1):
    p = peaks[i]; pn = peaks[i+1]
    rr = (pn-p)/fs
    a = p + int(.02*fs); b = p + int(.45*fs)
    # trough of dz in systolic window
    k = a + int(np.argmin(rheo_s[a:b]))
    # B: last local maximum before trough in [p-0.10, trough-0.06]
    lo = max(p-int(.10*fs), 0); hi = k-int(.06*fs)
    if hi <= lo+2: continue
    seg = rheo_s[lo:hi]
    # smooth local maxima; take the last point with derivative crossing to negative
    dseg = np.gradient(seg)
    cand = np.where((dseg[:-1] > 0) & (dseg[1:] <= 0))[0]
    if len(cand): b_pt = lo + cand[-1]
    else: b_pt = lo + int(np.argmax(seg))
    te = (k-b_pt)/fs
    dmax = -np.min(drdt[b_pt:k+1]) if k > b_pt else np.nan
    z0 = np.median(base[max(0,p-int(.05*fs)):min(len(base),pn)])
    rho=135.; L=25.
    sv = rho*(L**2)/(z0**2)*dmax*te
    amp = rheo_s[b_pt] - rheo_s[k]
    sv_amp = rho*(L**2)/(z0**2)*amp
    rows.append(dict(i=i, t_r=t[p], rr=rr, hr=60/rr, z0=z0,
                     te=te, dmax=dmax, amp=amp, sv=sv, sv_amp=sv_amp,
                     b_off=(b_pt-p)/fs, k_off=(k-p)/fs,
                     rheo_min=rheo_s[k], rheo_b=rheo_s[b_pt]))
cyc=pd.DataFrame(rows)
print(cyc[["rr","hr","z0","te","dmax","amp","sv","sv_amp"]].describe().T.to_string())
print("\nte quantiles:", np.percentile(cyc.te,[0,1,5,25,50,75,95,99,100]))
print("dmax quantiles:", np.percentile(cyc.dmax,[0,1,5,25,50,75,95,99,100]))
print("sv quantiles:", np.percentile(cyc.sv,[0,1,5,25,50,75,95,99,100]))
print("sv_amp quantiles:", np.percentile(cyc.sv_amp,[0,1,5,25,50,75,95,99,100]))
print("b_off quantiles:", np.percentile(cyc.b_off,[0,5,50,95,100]))
print("k_off quantiles:", np.percentile(cyc.k_off,[0,5,50,95,100]))
print("corr sv vs sv_amp", np.corrcoef(cyc.sv, cyc.sv_amp)[0,1])
print("ratio sv_amp/sv", np.median(cyc.sv_amp/cyc.sv))
print("corr te-rr", np.corrcoef(cyc.te,cyc.rr)[0,1])

# quality filters
q = cyc[(cyc.rr>.5)&(cyc.rr<1.6)&(cyc.te>.10)&(cyc.te<.45)&(cyc.dmax>.05)&(cyc.dmax<3)&(cyc.z0>15)&(cyc.z0<30)]
print("\nquality cycles:", len(q), "of", len(cyc))
print(q[["rr","hr","z0","te","dmax","sv","sv_amp"]].describe().T.to_string())

fig,ax=plt.subplots(2,3,figsize=(16,8))
ax[0,0].hist(cyc.te,bins=100); ax[0,0].set_title("te, с"); ax[0,0].set_xlabel("с")
ax[0,1].hist(cyc.dmax,bins=100); ax[0,1].set_title("max|dZ/dt|, Ом/с"); ax[0,1].set_xlabel("Ом/с")
ax[0,2].hist(cyc.sv,bins=100); ax[0,2].set_title("SV (L=25 см), мл"); ax[0,2].set_xlabel("мл")
ax[1,0].scatter(cyc.rr,cyc.te,s=2); ax[1,0].set_xlabel("RR, с"); ax[1,0].set_ylabel("te, с")
ax[1,1].scatter(cyc.te,cyc.sv,s=2); ax[1,1].set_xlabel("te, с"); ax[1,1].set_ylabel("SV, мл")
ax[1,2].scatter(cyc.sv,cyc.sv_amp,s=2); ax[1,2].set_xlabel("SV Кубичек, мл"); ax[1,2].set_ylabel("SV амплитудный, мл")
for a in ax.ravel(): a.grid(alpha=.25)
fig.tight_layout(); fig.savefig(OUT/"08_prototype_kubicek.png"); plt.close(fig)

fig,ax=plt.subplots(3,1,figsize=(16,9),sharex=True)
ax[0].plot(cyc.t_r,cyc.hr,".",ms=2); ax[0].set_ylabel("ЧСС")
ax[1].plot(cyc.t_r,cyc.sv,".",ms=2); ax[1].set_ylabel("SV, мл")
ax[2].plot(cyc.t_r,cyc.te,".",ms=2); ax[2].set_ylabel("te, с"); ax[2].set_xlabel("Время, с")
for a in ax: a.grid(alpha=.25)
fig.tight_layout(); fig.savefig(OUT/"08_prototype_timeseries.png"); plt.close(fig)
cyc.to_csv(ROOT/"results"/"tables"/"prototype_cycles.csv",index=False,encoding="utf-8-sig")
