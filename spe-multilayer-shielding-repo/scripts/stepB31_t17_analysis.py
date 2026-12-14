# -*- coding: utf-8 -*-
"""stepB31: T17 고통계 재실행 분석 — t17/T17_판정기준.md §2·§3·§4 절차 구현.

절차(고정):
  1. (셀, 구성) 선량 추정 = 반복 2회 선량 평균 d̄
  2. σ̂(Δ_ij) = |Δ_ij^(r1) − Δ_ij^(r2)| / √2   (실측, 자유도 1)
     독립-σ √(σ̄_i² + σ̄_j²) 병기 (σ̄ = 두 반복 σ 평균)
  3. 셀 1위 = d̄ 최소. 1위·2위 쌍 z = |Δ_12| / σ̂(Δ_12)
  4. 판정: 두 반복 1위 일치 & z≥2 → 구성 선택 유효
           두 반복 1위 일치 & z<2 → 약한 경향
           그 밖           → 구분 불가
  §4: cos 런 mean_launch_cos≠2/3(허용 ±0.01) 또는 n_backward>0 → 해당 런 무효.

사용: python scripts/stepB31_t17_analysis.py [results_dir]
"""
import sys, math
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "geant4" / "archive-1796272331151"

runs = pd.read_csv(ROOT / "t17" / "t17_runs.csv")
g4 = pd.read_csv(RES / "results_g4t17.csv")
dg = pd.read_csv(RES / "results_g4t17_diag.csv")

# --- §4 유효성 검사 -------------------------------------------------
diag = dg.set_index("tag")
bad = []
for tag in g4["tag"]:
    mc = diag.loc[tag, "mean_launch_cos"]
    nb = diag.loc[tag, "n_backward"]
    if "_pen" in tag:
        ok = abs(mc - 1.0) < 1e-9
    else:
        ok = abs(mc - 2 / 3) < 0.01
    if not ok or nb > 0:
        bad.append((tag, mc, nb))
print(f"[§4] 유효성: {len(g4)}런 중 무효 {len(bad)}런")
for t, mc, nb in bad:
    print(f"   무효 {t}  mean_cos={mc}  n_backward={nb}")

# --- 결과 결합 -------------------------------------------------------
df = runs.merge(g4[["tag", "dose_Gy_per_primary", "dose_Gy_sigma",
                    "nEvents"]], on="tag", how="inner")
df = df[~df["tag"].isin([b[0] for b in bad])]
have = df.groupby(["stage", "cell", "areal", "src"]).size().rename("n")
print("\n[데이터] 셀별 런 수:")
print(have.to_string())

# --- 셀 단위 분석 (§2) — src(cos/pen)는 서로 다른 입사 조건이므로 분리 --
out_rows = []
for (cell, areal, stage, src), sub in df.groupby(["cell", "areal", "stage", "src"]):
    reps = sorted(sub["rep"].unique())
    if len(reps) < 2:
        continue
    piv_d = sub.pivot(index="cfg", columns="rep", values="dose_Gy_per_primary")
    piv_s = sub.pivot(index="cfg", columns="rep", values="dose_Gy_sigma")
    piv_d = piv_d.dropna()
    if len(piv_d) < 2:
        continue
    dbar = piv_d.mean(axis=1)
    sbar = piv_s.mean(axis=1)
    win_r = {r: piv_d[r].idxmin() for r in reps}
    rank = dbar.sort_values()
    c1, c2 = rank.index[0], rank.index[1]
    d1, d2 = piv_d.loc[c1], piv_d.loc[c2]
    delta = (d2 - d1)                      # 절대값 대칭
    dvar = delta.diff().iloc[1] - delta.iloc[0]
    shat = abs(delta.iloc[1] - delta.iloc[0]) / math.sqrt(2)
    sig_ind = math.sqrt(sbar[c1] ** 2 + sbar[c2] ** 2)
    z = abs(delta.mean()) / shat if shat > 0 else float("inf")
    same_winner = win_r[reps[0]] == win_r[reps[1]] == c1
    verdict = ("구성 선택 유효" if same_winner and z >= 2
               else "약한 경향" if same_winner else "구분 불가")
    p = 1 - 0.5 * (1 + math.erf(z / math.sqrt(2)))  # 단측
    out_rows.append(dict(stage=stage, areal=areal, cell=cell, src=src,
                         ncfg=len(rank), first=c1, second=c2,
                         win_r1=win_r[reps[0]], win_r2=win_r[reps[1]],
                         dbar1=dbar[c1], dbar2=dbar[c2],
                         rel_gap=(dbar[c2] - dbar[c1]) / dbar[c1],
                         z=z, shat=shat, sig_ind=sig_ind, p=p,
                         verdict=verdict))
    print(f"\n[셀] {cell} A={areal} src={src} (stage{stage}, {len(rank)}구성)")
    print(f"  1위 {c1}  d̄={dbar[c1]:.4e}   2위 {c2}  d̄={dbar[c2]:.4e}"
          f"   상대차={(dbar[c2]-dbar[c1])/dbar[c1]*100:.2f}%")
    print(f"  반복별 1위: r1={win_r[reps[0]]}, r2={win_r[reps[1]]}")
    print(f"  σ̂(Δ)={shat:.3e} (독립σ={sig_ind:.3e})  z={z:.3f}  → {verdict}")

res = pd.DataFrame(out_rows)

# --- Holm 보정 (§3) — 등록 실험인 cos 런만 대상 -----------------------
cos_res = res[res["src"] == "cos"].copy()
if len(cos_res) > 1:
    m = len(cos_res)
    order = cos_res["p"].sort_values()
    cos_res["p_holm"] = 0.0
    prev = 0.0
    for k, (idx, p) in enumerate(order.items()):
        adj = max(prev, min(1.0, (m - k) * p))
        cos_res.loc[idx, "p_holm"] = adj
        prev = adj
    print("\n[Holm] cos 셀별 p(단측) → 보정 p:")
    print(cos_res[["cell", "areal", "p", "p_holm", "verdict"]]
          .to_string(index=False))

# --- 영역 단위 (§3) — cos 만 -------------------------------------------
plan = pd.read_csv(ROOT / "t17" / "t17_plan.csv")
typ = plan.set_index("cell")["typ"].to_dict()
cos_res["typ"] = cos_res["cell"].map(typ)
for t, g in cos_res.groupby("typ"):
    n_ok = (g["verdict"] == "구성 선택 유효").sum()
    msg = ("유효한 영역" if n_ok > len(g) / 2
           else "차이 미검출 영역" if n_ok == 0 else "부분 유효")
    print(f"\n[영역:{t}] {len(g)}셀 중 유효 {n_ok} → {msg}")

# pen 추가런 결과는 별도 표로 요약(판정 대상 아님)
pen_res = res[res["src"] == "pen"]
if len(pen_res):
    print("\n[pen 추가런 요약 — 등록 판정 대상 아님]")
    print(pen_res[["cell", "areal", "first", "second", "rel_gap",
                   "z", "verdict"]].to_string(index=False))

res.to_csv(ROOT / "t17" / "t17_analysis_stage1.csv", index=False)
print("\n저장: t17/t17_analysis_stage1.csv")
