"""Диагностика выбора точки B и длительности изгнания te."""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy.signal import savgol_filter

ROOT=Path(__file__).resolve().parents[1]
cyc=pd.read_csv(ROOT/"results"/"tables"/"prototype_cycles.csv")
df=pd.read_csv(ROOT/"data"/"raw"/"2024-10-10 15-58-01 018 rcms.csv",encoding="latin-1").rename(columns={
    "RHEO_1_m?é":"RHEO_1","BASE_1_?é":"BASE_1","ECG_V":"ECG"})
t=df.TIME_s.to_numpy(); fs=200.; rheo=df.RHEO_1.to_numpy()
from scipy.signal import butter, sosfiltfilt
rheo_f=sosfiltfilt(butter(3,.55,"highpass",fs=fs,output="sos"),rheo)
rheo_f=sosfiltfilt(butter(3,20.,"lowpass",fs=fs,output="sos"),rheo_f)
rheo_s=savgol_filter(rheo_f,int(.10*fs)//2*2+1,3)
drdt=savgol_filter(rheo_f,int(.08*fs)//2*2+1,3,deriv=1,delta=1/fs)

# choose examples at te quantiles
for qt in [.01,.1,.25,.5,.75,.9,.99]:
    target=cyc.te.quantile(qt)
    row=cyc.iloc[(cyc.te-target).abs().argmin()]
    p=int(round(row.t_r*fs)); k=p+int(round(row.k_off*fs)); b=p+int(round(row.b_off*fs))
    a=p-int(.25*fs); z=p+int(.6*fs)
    tt=(np.arange(a,z)-p)/fs
    fig,ax=plt.subplots(3,1,figsize=(12,7),sharex=True)
    ax[0].plot(tt,rheo_f[a:z]*1000,color="tab:blue",lw=1.2,label="ΔZ (0.55–20 Гц)")
    ax[0].plot(tt,rheo_s[a:z]*1000,color="k",lw=.7,alpha=.6,label="сглаж.")
    ax[0].axvline((b-p)/fs,color="tab:green",ls="--",label="B")
    ax[0].axvline((k-p)/fs,color="tab:red",ls="--",label="X (минимум)")
    ax[0].set_ylabel("мОм"); ax[0].legend(fontsize=7); ax[0].set_title(f"te={row.te:.3f} с, RR={row.rr:.3f} с, t={row.t_r:.1f} с")
    ax[1].plot(tt,drdt[a:z]*1000,color="tab:brown",lw=1)
    ax[1].axvline((b-p)/fs,color="tab:green",ls="--"); ax[1].axvline((k-p)/fs,color="tab:red",ls="--")
    ax[1].set_ylabel("dZ/dt, мОм/с")
    ax[2].plot(tt,df.ECG.to_numpy()[a:z],color="tab:green",lw=1)
    ax[2].set_ylabel("ECG, В"); ax[2].set_xlabel("с после R")
    fig.tight_layout(); fig.savefig(ROOT/f"results/figures/09_te_example_q{int(qt*100)}.png"); plt.close(fig)

# show 12 random cycles stacked
sel=cyc[(cyc.te>.12)&(cyc.te<.4)].sample(12,random_state=1)
fig,axes=plt.subplots(3,4,figsize=(18,10),sharex=True,sharey=True)
for ax,(_,row) in zip(axes.ravel(),sel.iterrows()):
    p=int(round(row.t_r*fs)); b=p+int(round(row.b_off*fs)); k=p+int(round(row.k_off*fs))
    a=p-int(.15*fs); z=p+int(.5*fs); tt=(np.arange(a,z)-p)/fs
    ax.plot(tt,rheo_s[a:z]*1000,color="tab:blue",lw=1)
    ax.axvline((b-p)/fs,color="tab:green",ls="--"); ax.axvline((k-p)/fs,color="tab:red",ls="--")
    ax.set_title(f"te={row.te:.2f}, RR={row.rr:.2f}",fontsize=8); ax.grid(alpha=.2)
fig.suptitle("Разметка B и X в отдельных циклах")
fig.tight_layout(); fig.savefig(ROOT/"results/figures/09_te_examples_grid.png"); plt.close(fig)
