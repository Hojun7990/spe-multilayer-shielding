# -*- coding: utf-8 -*-
"""stepB39: T17c 분석 — +2.50_Rb=3.000@A10 등록 상위4구성 고반복 확인.

보고 항목 (10차 정정 지시):
  1. 4구성 평균 선량(d̄, 10반복) + 1·2위 차이 90% CI(df=9, t=1.833)
  2. 등록 판정(z=3.37: P_LiH-HDPE_5050 > S_LiH 유효)과 T17c 순위 일치 여부
  3. 반복 간 변동 비교: 등록 σ̂=|Δr1−Δr2|/√2 vs T17c 반복 간 sd —
     과소 추정 배율 = sd_T17c / σ̂_등록 (모든 연속쌍+1·2위쌍)
  등록 판정 자체는 바꾸지 않음(사후 확인 병기용).

사용: python scripts/stepB39_t17c.py [results_dir]
"""
import math, sys
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "geant4"
T95_9 = 1.833

c = pd.read_csv(ROOT / "t17" / "t17c_runs.csv")
g4 = pd.read_csv(RES / "results_g4t17c.csv")
dg = pd.read_csv(RES / "results_g4t17c_diag.csv").set_index("tag")
df = c.merge(g4[["tag", "dose_Gy_per_primary", "dose_Gy_sigma"]], on="tag")

# 유효성(§4): cos → mean_launch_cos≈2/3, n_backward=0
bad = [t for t in df.tag
       if abs(dg.loc[t, "mean_launch_cos"] - 2/3) > 0.01
       or dg.loc[t, "n_backward"] > 0]
print(f"[유효성] {len(df)}런 중 무효 {len(bad)}: {bad[:5]}")

piv = df.pivot_table(index="cfg", columns="rep",
                     values="dose_Gy_per_primary", aggfunc="mean")
print(f"\n반복 수: {piv.shape[1]} (구성 {piv.shape[0]})")
dbar = piv.mean(axis=1).sort_values()
sd_i = piv.std(axis=1, ddof=1)

print("\n[T17c 평균 선량 — 10반복]")
for cfg in dbar.index:
    print(f"  {cfg:20s} d̄={dbar[cfg]:.4e}  반복간sd={sd_i[cfg]:.3e}"
          f"  ({sd_i[cfg]/dbar[cfg]*100:.2f}%)")

# 1·2위 차이 90% CI
r = dbar.index
print("\n[연속 순위 쌍 차이 Δ=d_j−d_i, 90% CI df=9]")
pairs = {}
for k in range(len(r) - 1):
    a, b = r[k], r[k + 1]
    dd = piv.loc[b] - piv.loc[a]
    m, s = dd.mean(), dd.std(ddof=1)
    lo, hi = m - T95_9*s/math.sqrt(10), m + T95_9*s/math.sqrt(10)
    pairs[(a, b)] = dict(m=m, s=s, lo=lo, hi=hi, rel=m/dbar[a])
    sig = "CI>0" if lo > 0 else ("CI<0" if hi < 0 else "0포함")
    print(f"  {k+1}위 {a} vs {k+2}위 {b}: Δ={m:+.3e} ({m/dbar[a]*100:+.2f}%)"
          f"  CI [{lo:+.3e}, {hi:+.3e}] ({lo/dbar[a]*100:+.2f}%"
          f"~{hi/dbar[a]*100:+.2f}%) → {sig}")

# 등록 판정 대조: 등록 1·2위 = P_LiH-HDPE_5050, S_LiH (z=3.37)
print("\n[등록 판정 대조] 등록: 1위 P_LiH-HDPE_5050, 2위 S_LiH (z=3.37)")
t1, t2 = r[0], r[1]
print(f"  T17c: 1위 {t1}, 2위 {t2}  → "
      f"{'순위 일치' if (t1, t2) == ('P_LiH-HDPE_5050', 'S_LiH') else '불일치/확인 필요'}")
dd = piv.loc["S_LiH"] - piv.loc["P_LiH-HDPE_5050"]
m, s = dd.mean(), dd.std(ddof=1)
lo, hi = m - T95_9*s/math.sqrt(10), m + T95_9*s/math.sqrt(10)
print(f"  등록쌍 Δ(S_LiH−P_LiH-HDPE_5050): {m:+.3e} "
      f"CI [{lo:+.3e}, {hi:+.3e}]  z10={m/s:.2f}")

# σ̂ 과소 추정 검사 — 등록 반복2 σ̂ vs T17c 반복 sd
print("\n[σ̂ 과소 추정 비교]")
runs = pd.read_csv(ROOT / "t17" / "t17_runs.csv")
g17 = pd.read_csv(RES / "results_g4t17.csv")
reg = runs.merge(g17[["tag", "dose_Gy_per_primary"]], on="tag")
reg = reg[(reg.cell == "g1=+2.50_Rb=3.000") & (reg.areal == 10)
          & (reg.src == "cos")]
rpiv = reg.pivot(index="cfg", columns="rep", values="dose_Gy_per_primary")
rbar = rpiv.mean(axis=1).sort_values()
print(f"등록 상위4: {[f'{c}={rbar[c]:.3e}' for c in rbar.index[:4]]}")
for (a, b) in [("P_LiH-HDPE_5050", "S_LiH"), ("S_LiH", "S_HDPE"),
               ("S_HDPE", "P_HDPE-LiH_5050")]:
    dd_r = rpiv.loc[b] - rpiv.loc[a]
    shat_reg = abs(dd_r.iloc[1] - dd_r.iloc[0]) / math.sqrt(2)
    dd_c = piv.loc[b] - piv.loc[a]
    sd_c = dd_c.std(ddof=1)              # 반복간 차이의 sd
    ratio = sd_c / shat_reg if shat_reg > 0 else float("inf")
    print(f"  {a} vs {b}: 등록 σ̂={shat_reg:.3e}  T17c 반복sd={sd_c:.3e}"
          f"  → 과소 추정 배율 ×{ratio:.1f}")

print("\n완료 — 결과는 보고서 §10 'T17c 확인' 항에 병기.")
