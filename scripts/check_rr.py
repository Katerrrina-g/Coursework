"""Проверка подозрительных RR-интервалов и потенциально пропущенных R-зубцов."""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd

ROOT=Path(__file__).resolve().parents[1]
df=pd.read_csv(ROOT/"data"/"raw"/"2024-10-10 15-58-01 018 rcms.csv",encoding="latin-1").rename(columns={"ECG_V":"ECG"})
t=df.TIME_s.to_numpy(); ecg=df.ECG.to_numpy()
for a,b in [(495,510),(1570,1585),(2090,2105),(2253,2278),(2568,2583)]:
    m=(t>=a)&(t<=b)
    fig,ax=plt.subplots(figsize=(14,4))
    ax.plot(t[m],ecg[m],lw=1.3,color="tab:green")
    ax.set_xlabel("Время, с"); ax.set_ylabel("ECG, В"); ax.set_title(f"ECG {a}–{b} с")
    fig.tight_layout(); fig.savefig(ROOT/f"results/figures/10_rr_check_{a}_{b}.png"); plt.close(fig)
print("done")
