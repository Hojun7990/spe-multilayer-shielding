# -*- coding: utf-8 -*-
"""stepB37: T17b 반복확장 + T17pB/pF 물리목록 민감도 분석 (10차 지시서 (나)(다)).

(다) 물리 목록: 같은 (셀,구성,반복)의 QGSP_BERT_HP(T17pQB) vs FTFP_BERT_HP
    (T17pFB) 선량 쌍 비교 — 동일 seed 쌍이므로 입자 별 체계차만 남는다.
    측정된 목록-간 상대차의 분포로 최종 동등 한계 δ를 정한다.

(나) T17b: 셀당 ~10구성 × 반복 10회. 연속 순위 쌍(1-2…4-5)의 차이를
    반복 10회로 분산 추정(df=9, t_0.95=1.833)해 90% CI + TOST(δ=측정값)로
    동등성 판정. 계열 수준도 같은 방식.

사용: python scripts/stepB37_t17x_analysis.py [results_dir]
"""
import sys, math
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stepB28_var_ratio import family

ROOT = Path(__file__).resolve().parent.parent
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "geant4"

T95_9 = 1.833      # t(0.95, df=9)  반복 10회
T95_2 = 2.920      # t(0.95, df=2)  반복 3회 (물리목록 쌍)
HRICH = {"단층수소리치", "수소리치외층"}

x = pd.read_csv(ROOT / "t17" / "t17x_runs.csv")
g4 = pd.read_csv(RES / "results_g4t17x.csv")
df = x.merge(g4[["tag", "dose_Gy_per_primary", "dose_Gy_sigma"]],
             on="tag", how="inner")
print(f"[데이터] 매니페스트 {len(x)} / 결과 {len(g4)} / 병합 {len(df)}")

phys = df[df["tier"].isin(["T17pB", "T17pF"])].copy()
rep10 = df[df["tier"] == "T17b"].copy()

# ======================================================================
# (다) 물리 목록 쌍 비교 → δ 측정
# ======================================================================
print("\n" + "=" * 70)
print("(다) 물리 목록 민감도: QGSP_BERT_HP vs FTFP_BERT_HP (동일 seed 쌍)")
print("=" * 70)

pb = phys[phys["tier"] == "T17pB"].set_index(["cell", "cfg", "rep"])
pf = phys[phys["tier"] == "T17pF"].set_index(["cell", "cfg", "rep"])
common = pb.index.intersection(pf.index)
print(f"쌍 수: {len(common)} (pB {len(pb)}, pF {len(pf)})")

pairs = pd.DataFrame({
    "dB": pb.loc[common, "dose_Gy_per_primary"],
    "dF": pf.loc[common, "dose_Gy_per_primary"],
    "sB": pb.loc[common, "dose_Gy_sigma"],
    "sF": pf.loc[common, "dose_Gy_sigma"],
})
pairs["rel"] = (pairs["dF"] - pairs["dB"]) / pairs["dB"]   # F대비 B, B 기준
pairs["absrel"] = pairs["rel"].abs()

# 시드가 같아도 물리 목록이 다르면 같은 입자가 다른 상호작용 → 차이는
# '체계 오프셋 + 잔여 통계' 혼합. 쌍별 차이를 표본으로 본다.
q = pairs["absrel"].quantile([0.5, 0.9, 0.95])
mu = pairs["rel"].mean()
sd = pairs["rel"].std(ddof=1)
n = len(pairs)
ci_lo, ci_hi = mu - T95_2 * sd / math.sqrt(n), mu + T95_2 * sd / math.sqrt(n)
print(f"쌍별 상대차 (F−B)/B:  평균 {mu*100:+.2f}%  sd {sd*100:.2f}%")
print(f"  평균의 ~90% CI: [{ci_lo*100:+.2f}%, {ci_hi*100:+.2f}%]")
print(f"  |상대차| 분위: 중앙 {q[0.5]*100:.2f}%  p90 {q[0.9]*100:.2f}%"
      f"  p95 {q[0.95]*100:.2f}%  최대 {pairs['absrel'].max()*100:.2f}%")

# 구성별 평균 차이 (반복 3회 평균) — 목록-유발 체계 오프셋
percfg = pairs.groupby(["cell", "cfg"]).agg(
    m=("rel", "mean"), s=("rel", "std"), k=("rel", "size"))
percfg["lo"] = percfg["m"] - T95_2 * percfg["s"] / percfg["k"] ** 0.5
percfg["hi"] = percfg["m"] + T95_2 * percfg["s"] / percfg["k"] ** 0.5
print("\n구성별 평균 상대차 (F−B)/B [90% CI]:")
worst = 0.0
for (cell, cfg), r in percfg.iterrows():
    flag = ""
    bound = max(abs(r["lo"]), abs(r["hi"]))
    if bound > worst:
        worst = bound
    print(f"  {cell} {cfg}: {r['m']*100:+.2f}% "
          f"[{r['lo']*100:+.2f}%, {r['hi']*100:+.2f}%]")

# δ 설정: |쌍 차이|의 p95와 구성별 평균 차이의 최대 절대값을 상회하는
# 반올림 값. 구성별 CI는 반복 3회(df=2)라 넓으므로 상한 자체는 과대.
max_cfg_mean = percfg["m"].abs().max()
import math as _m
delta_meas = _m.ceil(max(q[0.95], max_cfg_mean) * 20) / 20   # 5% 단위 올림
print(f"\n→ 측정 기반 δ: p95={q[0.95]*100:.2f}%  최대|구성평균|={max_cfg_mean*100:.2f}%"
      f"  (구성CI 최대 {worst*100:.1f}%는 df=2 과대)  → δ = {delta_meas*100:.0f}%")
DELTA = delta_meas

# ======================================================================
# (나) T17b: 연속 순위 쌍 TOST (df=9)
# ======================================================================
print("\n" + "=" * 70)
print(f"(나) T17b 반복 10회 — 연속 순위 쌍 TOST, δ={DELTA*100:.1f}%")
print("=" * 70)

def tost(lo, hi, d):
    if lo > -d and hi < d:
        return "동등"
    if hi < -d:
        return "유의한 차이(음)"
    if lo > d:
        return "유의한 차이(양)"
    return "부분(판정 불가)"

out = []
for (cell, areal), sub in rep10.groupby(["cell", "areal"]):
    piv = sub.pivot_table(index="cfg", columns="rep",
                          values="dose_Gy_per_primary", aggfunc="mean")
    piv = piv.dropna()
    dbar = piv.mean(axis=1)
    rank = dbar.sort_values()
    print(f"\n===== {cell} A={areal} ({len(rank)}구성, {piv.shape[1]}반복) =====")
    print("순위: " + ", ".join(f"{i+1}.{c}({dbar[c]:.2e})"
                              for i, c in enumerate(rank.index[:7])))
    nrep = piv.shape[1]
    t95 = T95_9 if nrep == 10 else None
    for k in range(min(4, len(rank) - 1)):
        a, b = rank.index[k], rank.index[k + 1]
        dd = piv.loc[b] - piv.loc[a]
        m, s = dd.mean(), dd.std(ddof=1)
        se = s / math.sqrt(nrep)
        lo, hi = m - t95 * se, m + t95 * se
        rel = lambda v: v / dbar[a]
        v = tost(rel(lo), rel(hi), DELTA)
        out.append(dict(cell=cell, areal=areal, pair=f"{k+1}-{k+2}",
                        a=a, b=b, rel_m=rel(m), lo=rel(lo), hi=rel(hi),
                        verdict=v))
        print(f"  {k+1}위 {a} vs {k+2}위 {b}: {rel(m)*100:+.2f}% "
              f"90%CI [{rel(lo)*100:+.2f}%, {rel(hi)*100:+.2f}%] → {v}")

    # 계열 수준: 반복별 (수소다량 평균 − 나머지 평균)/나머지
    sub = sub.copy()
    sub["hr"] = sub["cfg"].map(family).isin(HRICH)
    diffs = []
    for rep, g in sub.groupby("rep"):
        mh = g.loc[g["hr"], "dose_Gy_per_primary"].mean()
        mo = g.loc[~g["hr"], "dose_Gy_per_primary"].mean()
        diffs.append((mh - mo) / mo)
    diffs = pd.Series(diffs)
    m, s = diffs.mean(), diffs.std(ddof=1)
    lo, hi = m - t95 * s / math.sqrt(nrep), m + t95 * s / math.sqrt(nrep)
    print(f"  계열차(H−나머지)/나머지: {m*100:+.2f}%  "
          f"90%CI [{lo*100:+.2f}%, {hi*100:+.2f}%] → {tost(lo, hi, DELTA)}"
          f"  (수소다량 n={sub['hr'].sum()//nrep})")

res = pd.DataFrame(out)
res.to_csv(ROOT / "t17" / "t17b_tost.csv", index=False)
print("\n저장: t17/t17b_tost.csv")
print("\n[TOST 요약] 판정 분포:", res["verdict"].value_counts().to_dict())
