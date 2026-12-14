#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""stepB32_oltaris_protocolB.py — 7차 지시서 과업1: 규약 B 비교치 재계산.

배경: 7차에서 OLTARIS slab = "환경의 전 방향 플루언스가 수직 두께를 지나는 경우"
(구 중심 선량과 비 0.987–0.990)로 확정 → 정합 규약은 B(법선입사 응답 × A_src × 사건
플루언스). 규약 D는 정합 비교가 아님(병기하되 표시).

데이터 출처(전부 법선입사):
  단층 S_Al/S_HDPE: T16 pen (run_T16-00001~0006, N=10⁶, seed 21001+) +
                    T1 buggy 런 (run_T1-*, N=10⁵, 기본 seed, 버그로 법선입사
                    확정 — meanLaunchCos=1.0).
                    두 런을 역분산 가중 합산(재현성 확인된 조합).
  P_HDPE-B4C_5050: T16에 법선입사 없음 → T1 buggy 런 단독
                    (A20 = HDPE 10 + B4C 10 g/cm², HDPE가 환경 쪽 — layers 파일
                    바깥층 HDPE 확인).
  규약 D(병기): T15 fixed-binary cos 런 (archive-1796180709440, N=10⁶,
                    meanLaunchCos=0.667 확인). HDPE-B4C는 cos 런 없음 → n/a.

정규화 사슬(규약 B): D_mGy = d [Gy/prim] × F(>1MeV) [/cm²] × A_src [10⁴ cm²] × 10³.
  F(GLE05)=4.802e9, F(GLE10)=2.309e10 /cm² (3차 확인값).
규약 D: D_mGy = d_cos × F_omni × A_src/4 × 10³  (한쪽면 통과 = F_omni·A/4).
환산 인자: 단위 omni 플루언스당 cos/법선 = (d_cos/d_pen)/4.
"""
import os, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T16 = os.path.join(ROOT, "geant4", "archive-1796187190654", "results_g4t16.csv")
T15 = os.path.join(ROOT, "geant4", "archive-1796180709440", "results_g4t15.csv")
MAIN = os.path.join(ROOT, "geant4", "results_g4.csv")

A_SRC = 1e4                      # cm² (1 m × 1 m 소스 면)
F = {"GLE05_Feb1956": 4.802e9, "GLE10_Nov1960": 2.309e10}   # /cm², F(>1MeV)
OLT = {("GLE05_Feb1956","S_Al"): 249.5204,
       ("GLE05_Feb1956","S_HDPE"): 183.3729,
       ("GLE10_Nov1960","S_Al"): 153.6481,
       ("GLE10_Nov1960","S_HDPE"): 96.14,
       # HDPE-B4C: 출구(14.61 cm) 값 — 사용자 입력 대기 (comparison_template 공란)
       }
# 규약 B 기준값으로 쓸 OLTARIS 구 중심 선량도 참고로 병기
SPH = {("GLE05_Feb1956","S_Al"): 252.6,
       ("GLE10_Nov1960","S_Al"): 155.2,
       ("GLE05_Feb1956","S_HDPE"): 185.8}

# T16 pen 런 (N=10⁶)
T16RUN = {("GLE05_Feb1956","S_Al"): "GLE05_Feb1956__S_Al_pen",
          ("GLE05_Feb1956","S_HDPE"): "GLE05_Feb1956__S_HDPE_pen",
          ("GLE10_Nov1960","S_Al"): "GLE10_Nov1960__S_Al_pen",
          ("GLE10_Nov1960","S_HDPE"): "GLE10_Nov1960__S_HDPE_pen"}
# T1 buggy 런 (N=10⁵, 기본 seed) — 전 조건 법선입사
T1TAG = {c: f"{s}__{cfg}" for c,(s,cfg) in
         [((s,cfg),(s,cfg)) for s in F for cfg in
          ("S_Al","S_HDPE","P_HDPE-B4C_5050")]}
# T15 fixed-binary cos (N=10⁶)
T15COS = {("GLE05_Feb1956","S_Al"): "GLE05_Feb1956_S_Al_cos",
          ("GLE05_Feb1956","S_HDPE"): "GLE05_Feb1956_S_HDPE_cos",
          ("GLE10_Nov1960","S_Al"): "GLE10_Nov1960_S_Al_cos",
          ("GLE10_Nov1960","S_HDPE"): "GLE10_Nov1960_S_HDPE_cos",
          ("GLE05_Feb1956","P_LiH-HDPE_5050"): "GLE05_Feb1956_P_LiH-HDPE_5050_cos",
          ("GLE10_Nov1960","P_LiH-HDPE_5050"): "GLE10_Nov1960_P_LiH-HDPE_5050_cos"}

CONDS = [(s,cfg) for s in F for cfg in ("S_Al","S_HDPE","P_HDPE-B4C_5050")]


def get(f, tag):
    d = f[f.tag.astype(str).str.strip() == tag]
    if not len(d):
        return None
    x = d.iloc[0]
    return float(x.dose_Gy_per_primary), float(x.dose_Gy_sigma), int(x.nEvents)


def main():
    t16 = pd.read_csv(T16); t15 = pd.read_csv(T15); m0 = pd.read_csv(MAIN)

    print("정규화 사슬: D_mGy = d[Gy/prim] × F(>1MeV) [/cm²] × A_src=10⁴ cm² × 10³")
    print("F: GLE05=4.802e9, GLE10=2.309e10 /cm² | 규약 D: 한쪽면 통과 F_omni·A/4\n")
    hdr = (f"{'조건':34} {'런(출처)':40} {'d [Gy/prim]':22} "
           f"{'D_B [mGy]':>10} {'OLT':>8} {'OLT/G4_B':>9}")
    print(hdr); print("-"*len(hdr))

    rows = []
    for spe, cfg in CONDS:
        runs = []
        if (spe,cfg) in T16RUN:
            v = get(t16, T16RUN[(spe,cfg)])
            runs.append(("T16 pen (N=10⁶, seed21001+)", *v))
        v = get(m0, T1TAG[(spe,cfg)])
        if v:
            runs.append(("T1 buggy 기본seed (N=10⁵)", *v))
        # 역분산 가중 합산
        ds = np.array([r[1] for r in runs]); ss = np.array([r[2] for r in runs])
        w = 1/ss**2
        d = float((ds*w).sum()/w.sum()); sd = float(1/np.sqrt(w.sum()))
        D = d*F[spe]*A_SRC*1e3; sD = sd*F[spe]*A_SRC*1e3
        olt = OLT.get((spe,cfg), np.nan)
        ratio = olt/D if np.isfinite(olt) else np.nan
        sratio = ratio*sD/D if np.isfinite(ratio) else np.nan
        for lab,dd,ss2,nn in runs:
            print(f"{spe} {cfg:18} {lab:40} {dd:.4e}±{ss2:.1e}")
        print(f"{spe} {cfg:18} {'합산':40} {d:.4e}±{sd:.1e} "
              f"{D:10.2f} {olt:8.2f} {ratio:9.2f}±{sratio:.2f}")
        # 규약 D (정합 아님, 병기) — 해당 cfg의 cos 런만 사용 (다른 구성 대체 금지)
        ck = (spe,cfg)
        dD = np.nan
        conv = np.nan
        if ck in T15COS:
            vc = get(t15, T15COS[ck])
            if vc:
                DD = vc[0]*F[spe]*A_SRC/4*1e3
                sDD = vc[1]*F[spe]*A_SRC/4*1e3
                conv = vc[0]/d/4
                if np.isfinite(olt):
                    dD = olt/DD
                print(f"  규약D(정합 아님): d_cos={vc[0]:.3e} → D={DD:.2f} mGy "
                      f"OLT/D={dD:.2f}±{dD*sDD/DD if np.isfinite(dD) else np.nan:.2f} "
                      f"| cos/pen per omni = {conv:.3f}")
        if (spe,cfg) in SPH:
            print(f"  (참고) OLTARIS 구 중심 {SPH[(spe,cfg)]} mGy / slab "
                  f"{olt:.2f} → 비 {olt/SPH[(spe,cfg)]:.3f}")
        rows.append(dict(spe=spe,cfg=cfg,nrun=len(runs),d=d,sd=sd,D=D,sD=sD,
                         olt=olt,ratio=ratio,sratio=sratio,ratioD=dD,conv=conv))
        print()
    pd.DataFrame(rows).to_csv(os.path.join(ROOT,"oltaris","protocolB_result.csv"),
                              index=False)
    print("saved oltaris/protocolB_result.csv")


if __name__ == "__main__":
    main()
