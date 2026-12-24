"""Предварительный анализ трёх дыхательных состояний на прототипных циклах."""
from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd

ROOT=Path(__file__).resolve().parents[1]
cyc=pd.read_csv(ROOT/"results"/"tables"/"prototype_cycles.csv")
# correct units: prototype csv was made before unit fix -> dmax mOhm/s, sv 1000x
cyc["dmax"]=cyc["dmax"]/1000
cyc["sv"]=cyc["sv"]/1000
cyc["sv_amp"]=cyc["sv_amp"]/1000
cyc["te"]=cyc["te"]
# quality
q=(cyc.rr.between(.5,1.6)&cyc.te.between(.10,.40)&cyc.dmax.between(.05,3)&
   cyc.z0.between(15,30))
cyc["quality"]=q
states={
 "normal":[(600,830),(900,1440),(1600,1750),(1840,1925),(2120,2240),(2400,2500),(2700,2900),(3000,3200),(3400,3500)],
 "inhale":[(254.2,290),(1792.8,1831),(2352.2,2371.5),(2957.2,2985.2),(3262.8,3290.2)],
 "exhale":[(476,493.2),(1558,1570.8),(3360.2,3371)],
}
cyc["state"]="other"
for s,ints in states.items():
    m=np.zeros(len(cyc),dtype=bool)
    for a,b in ints: m |= (cyc.t_r>=a)&(cyc.t_r<=b)
    cyc.loc[m,"state"]=s
print(cyc.groupby("state").agg(n=("i","size"),hr_mean=("hr","mean"),hr_sd=("hr","std"),
    sv_mean=("sv","mean"),sv_sd=("sv","std"),sv_med=("sv","median"),
    te_mean=("te","mean"),dmax_mean=("dmax","mean"),z0_mean=("z0","mean")).to_string())
print("\nquality only:")
print(cyc[cyc.quality].groupby("state").agg(n=("i","size"),hr_mean=("hr","mean"),hr_sd=("hr","std"),
    sv_mean=("sv","mean"),sv_sd=("sv","std"),sv_med=("sv","median"),
    sv_min=("sv","min"),sv_max=("sv","max")).to_string())
# per-state 10s block means
for s,ints in states.items():
    sub=cyc[(cyc.state==s)&cyc.quality]
    if len(sub)==0: continue
    block=np.floor(sub.t_r/10)*10
    bm=sub.groupby(block).agg(hr=("hr","mean"),sv=("sv","mean"),n=("i","size"))
    print(f"\n{s}: blocks={len(bm)} hr {bm.hr.mean():.2f}±{bm.hr.std():.2f} sv {bm.sv.mean():.2f}±{bm.sv.std():.2f}")
    print(bm.round(2).to_string())
