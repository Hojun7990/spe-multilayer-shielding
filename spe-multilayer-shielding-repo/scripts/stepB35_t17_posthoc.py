# -*- coding: utf-8 -*-
"""stepB35: T17 파일럿 사후(post-hoc) 분석 — 9차 추가지시 (4).

파일럿 120런(2셀)의 측정값:
  1. 셀별 상위 5구성의 연속 순위 쌍(1-2, 2-3, 3-4, 4-5)에 대해
     Δ̄ ± 90% CI (실측 σ̂=|Δr1−Δr2|/√2, t(0.95,1)=6.314) 산출.
     TOST 등가 한계 δ를 매개변수로 받아 평가 — δ는 물리 모형 계통오차
     근거가 문헌 확인 안 되면 '검증 불가'로 표시.
  2. 계열 수준: 수소 다량 계열(단층수소리치+수소리치외층) 대 나머지의
     평균 선량 차이 — 반복별 값 + 90% CI.
  3. 동등성 판정: 90% CI 전체가 ±δ 안이면 '동등', 한쪽만 넘으면 '부분',
     차이 방향으로 CI가 ±δ 밖이면 '유의한 차이'.

본 분석은 파일럿 이후의 사후 분석이다 — 판정기준(t17/T17_판정기준.md)에
없던 평가이며, 결과는 설계 판정과 별도 기록한다.
"""
import math
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stepB28_var_ratio import family   # 계열 분류 함수 재사용

ROOT = Path(__file__).resolve().parent.parent
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "geant4" / "archive-1796272331151"

T95_1 = 6.314   # t(0.95, df=1)
HRICH = {"단층수소리치", "수소리치외층"}

runs = pd.read_csv(ROOT / "t17" / "t17_runs.csv")
g4 = pd.read_csv(RES / "results_g4t17.csv")
df = runs.merge(g4[["tag", "dose_Gy_per_primary", "dose_Gy_sigma"]],
                on="tag", how="inner")

DELTAS = [0.05, 0.10]   # 후보 동등 한계(상대비) — 문헌 근거는 별도 표기


def ci90(dbar, shat):
    return dbar - T95_1 * shat, dbar + T95_1 * shat


def tost(lo, hi, d):
    if lo > -d and hi < d:
        return "동등"
    if hi < -d:
        return "유의한 차이(음)"
    if lo > d:
        return "유의한 차이(양)"
    return "부분(판정 불가)"


for cell, sub in df.groupby("cell"):
    piv_d = sub.pivot(index="cfg", columns="rep",
                      values="dose_Gy_per_primary").dropna()
    dbar = piv_d.mean(axis=1)
    rank = dbar.sort_values()
    rel = lambda a, b: (dbar[b] - dbar[a]) / dbar[a]

    print(f"\n===== 셀 {cell} ({len(rank)}구성) =====")
    print("상위 5: " + ", ".join(f"{i+1}.{c}" for i, c
                               in enumerate(rank.index[:5])))

    # --- 연속 순위 쌍 1-2 … 4-5 -----------------------------------
    print("\n[연속 쌍 차이 — 상대비 Δ/d̄1위측, 90% CI]")
    for k in range(4):
        a, b = rank.index[k], rank.index[k + 1]
        dd = piv_d.loc[b] - piv_d.loc[a]          # rep별 차이
        dbar_ = dd.mean()
        shat = abs(dd.iloc[1] - dd.iloc[0]) / math.sqrt(2)
        lo, hi = ci90(dbar_, shat)
        # 상대 단위(1위측 선량 대비)로 환산
        rel_m, rel_lo, rel_hi = (v / dbar[a] for v in (dbar_, lo, hi))
        line = (f"  {k+1}위 {a} vs {k+2}위 {b}: Δ={dbar_:.3e} "
                f"({rel_m*100:+.2f}%)  90%CI [{rel_lo*100:+.2f}%"
                f", {rel_hi*100:+.2f}%]")
        for dlt in DELTAS:
            line += f"  δ={int(dlt*100)}%→{tost(rel_lo, rel_hi, dlt)}"
        print(line)

    # --- 계열 수준: 수소 다량 vs 나머지 ----------------------------
    sub2 = sub.copy()
    sub2["fam"] = sub2["cfg"].map(family)
    sub2["hr"] = sub2["fam"].isin(HRICH)
    for rep in sorted(sub2["rep"].unique()):
        r = sub2[sub2["rep"] == rep]
        mh = r.loc[r["hr"], "dose_Gy_per_primary"].mean()
        mo = r.loc[~r["hr"], "dose_Gy_per_primary"].mean()
        print(f"  rep{rep}: 수소다량 평균={mh:.4e} (n={r['hr'].sum()}) "
              f"나머지={mo:.4e} (n={(~r['hr']).sum()}) "
              f"비(H/나머지)={mh/mo:.3f}")
    dd = (sub2[sub2["hr"]].pivot(index="cfg", columns="rep",
           values="dose_Gy_per_primary").mean(axis=0)
          - sub2[~sub2["hr"]].pivot(index="cfg", columns="rep",
           values="dose_Gy_per_primary").mean(axis=0))
    dbar_ = dd.mean()
    shat = abs(dd.iloc[1] - dd.iloc[0]) / math.sqrt(2)
    lo, hi = ci90(dbar_, shat)
    mo = sub2.loc[~sub2["hr"], "dose_Gy_per_primary"].mean()
    print(f"  계열차(H−나머지) = {dbar_:.3e} ({dbar_/mo*100:+.2f}%)  "
          f"90%CI [{lo/mo*100:+.2f}%, {hi/mo*100:+.2f}%]")
    for dlt in DELTAS:
        print(f"    TOST δ={int(dlt*100)}% → "
              f"{tost(lo/mo, hi/mo, dlt)}")
