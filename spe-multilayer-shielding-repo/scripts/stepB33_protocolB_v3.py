# -*- coding: utf-8 -*-
# stepB33_protocolB_v3.py — 규약B v3: T15 buggy pen 런 선량을 diag 유도값 대신
# buggy_t15_pencilbeam/results_g4t15.csv의 실측값으로 대체한 재계산.
# 입력: oltaris/buggy_t15_pen_dose.csv (tag, dose_Gy_per_primary, dose_Gy_sigma, nEvents)
# 출력: oltaris/protocolB_result_v3.csv
import os
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A_SRC, F = 1e4, {"GLE05_Feb1956": 4.802e9, "GLE10_Nov1960": 2.309e10}
OLT = {("GLE05_Feb1956","S_Al"):249.5204, ("GLE05_Feb1956","S_HDPE"):183.3729,
       ("GLE10_Nov1960","S_Al"):153.6481, ("GLE10_Nov1960","S_HDPE"):96.14,
       ("GLE05_Feb1956","P_HDPE-B4C_5050"):203.80, ("GLE10_Nov1960","P_HDPE-B4C_5050"):110.20}
T16 = pd.read_csv(os.path.join(ROOT,"geant4/archive-1796187190654/results_g4t16.csv"))
M0 = pd.read_csv(os.path.join(ROOT,"geant4/results_g4.csv"))
B15 = pd.read_csv(os.path.join(ROOT,"oltaris/buggy_t15_pen_dose.csv"))

def row(df, tag):
    d = df[df.tag.astype(str).str.strip()==tag]
    return (float(d.iloc[0].dose_Gy_per_primary), float(d.iloc[0].dose_Gy_sigma)) if len(d) else None

rows=[]
for spe in F:
    for cfg in ("S_Al","S_HDPE","P_HDPE-B4C_5050","P_LiH-HDPE_5050"):
        runs=[]
        v = row(T16, f"{spe}__{cfg}_pen")
        if v: runs.append(("T16 pen", *v))
        for suf in ("","_cos"):
            v = row(B15, f"{spe}__{cfg}" if suf=="" else f"{spe}_{cfg}_cos")
            if v: runs.append((f"T15 buggy {'__' if suf=='' else 'cos태그'}", *v))
        v = row(M0, f"{spe}__{cfg}")
        if v: runs.append(("T1 buggy", *v))
        if not runs: continue
        ds=np.array([r[1] for r in runs]); ss=np.array([r[2] for r in runs])
        w=1/ss**2; d=(ds*w).sum()/w.sum(); sd=1/np.sqrt(w.sum())
        D,sD=d*F[spe]*A_SRC*1e3, sd*F[spe]*A_SRC*1e3
        olt=OLT.get((spe,cfg),np.nan)
        ratio,sratio=(olt/D, olt/D*sD/D) if np.isfinite(olt) else (np.nan,np.nan)
        low = cfg=="P_HDPE-B4C_5050"
        rows.append(dict(spe=spe,cfg=cfg,nrun=len(runs),d=d,sd=sd,D=D,sD=sD,
                         olt=olt,ratio=ratio,sratio=sratio,lowstat=low))
        print(f"{spe} {cfg:18} D={D:.2f}±{sD:.2f} OLT={olt} OLT/G4={ratio:.3f}±{sratio:.3f}"
              +(" [저통계]" if low else ""))
pd.DataFrame(rows).to_csv(os.path.join(ROOT,"oltaris/protocolB_result_v3.csv"),index=False)
print("saved oltaris/protocolB_result_v3.csv")
