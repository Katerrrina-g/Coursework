"""Классификация найденных задержек дыхания по уровню BASE_1."""
from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd
from scipy.signal import butter, sosfiltfilt

ROOT=Path(__file__).resolve().parents[1]
CSV=ROOT/"data"/"raw"/"2024-10-10 15-58-01 018 rcms.csv"
df=pd.read_csv(CSV,encoding="latin-1").rename(columns={
    "RHEO_1_m?é":"RHEO_1","BASE_1_?é":"BASE_1","ECG_V":"ECG"})
t=df["TIME_s"].to_numpy(); fs=200.
rheo=df["RHEO_1"].to_numpy(); base=df["BASE_1"].to_numpy()
sos=butter(3,[.08,.6],"bandpass",fs=fs,output="sos")
resp=sosfiltfilt(sos,rheo)

segs=[(254.2,290.0),(476.0,493.2),(1478.8,1490.8),(1558.0,1570.8),
      (1792.8,1831.0),(2081.8,2089.2),(2352.2,2371.5),(2555.8,2568.0),
      (2957.2,2985.2),(3262.8,3290.2),(3360.2,3371.0),(3778.0,3784.8)]
rows=[]
for a,b in segs:
    m=(t>=a)&(t<=b)
    # local baseline: 120 s before/after excluding hold and 10 s around it
    mb=((t>=a-120)&(t<a-5))|((t>b+5)&(t<=b+120))
    # detrend base slow drift by subtracting rolling median? just medians
    bhold=np.median(base[m]); blocal=np.median(base[mb])
    # deep breath peak before: max base in 40 s before
    mp=(t>=a-45)&(t<a)
    bmax=base[mp].max() if mp.any() else np.nan
    rows.append(dict(t0=round(a,1), t1=round(b,1), dur=round(b-a,1),
        resp_std=round(float(np.std(resp[m])),2),
        base_hold=round(float(bhold),3), base_local=round(float(blocal),3),
        base_delta=round(float(bhold-blocal),3), base_pre_max=round(float(bmax),3),
        base_after_max=round(float(base[(t>b)&(t<b+40)].max()),3)))
out=pd.DataFrame(rows)
print(out.to_string(index=False))
out.to_csv(ROOT/"results"/"tables"/"explore_hold_candidates.csv",index=False,encoding="utf-8-sig")
