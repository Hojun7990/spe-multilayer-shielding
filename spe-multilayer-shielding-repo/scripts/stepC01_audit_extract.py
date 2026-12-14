# -*- coding: utf-8 -*-
"""stepC01_audit_extract.py — 11차 지시서 과업A: 기존 원자료에서 논문 보완 수치
일괄 추출 (읽기 전용). 모든 수치는 CSV 원값 그대로 + 출처를 함께 출력한다.

입력(모두 읽기 전용):
  t17/t17_runs.csv, t17/t17_analysis_stage1.csv, t17/t17_plan.csv,
  t17/t17_family_all.csv, t17/t17b_family_sens.csv, t17/t17b_tost_sens.csv,
  t17/t17x_runs.csv, t17/t17c_runs.csv, t17/t16b_depth_eval.csv,
  geant4/results_g4t17.csv, geant4/results_g4t17x.csv,
  geant4/results_g4t17c.csv, geant4/results_g4{,1,2,3}.csv (있으면)
출력: 표준출력 보고만 (파일 쓰기 없음)
"""
import sys, math, os
import numpy as np
import pandas as pd
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
T17 = ROOT / "t17"
GEO = ROOT / "geant4"
T95_9 = 1.833
Z95 = 1.645

HRICH = {"단층수소리치", "수소리치외층"}
CELLNO = {  # 연구_인수인계_전체보고서.md §3.2 공식 번호
    1: ("g1=-0.50_Rb=3.000", 10), 2: ("g1=-0.50_Rb=3.000", 20),
    3: ("g1=+1.50_Rb=1.845", 10), 4: ("g1=+1.50_Rb=1.845", 20),
    5: ("g1=+2.50_Rb=3.000", 10), 6: ("g1=+2.50_Rb=3.000", 20),
    7: ("g1=+1.00_Rb=0.430", 10), 8: ("g1=+1.00_Rb=0.698", 20),
    9: ("g1=+2.50_Rb=1.135", 10), 10: ("g1=+2.50_Rb=1.135", 20),
}
NOCELL = {v: k for k, v in CELLNO.items()}


def family(cfg):
    """stepB28_var_ratio.py 36-45행과 동일 로직 (재구현, 원본 미수정)."""
    if not isinstance(cfg, str):
        return "기타"
    if cfg.startswith("T_"):
        return "삼층"
    if cfg.startswith("S_"):
        return "단층수소리치" if cfg in ("S_HDPE", "S_LiH") else "단층비수소"
    outer = cfg.split("_")[1].split("-")[0]
    return {"W": "graded-Z", "Al": "graded-Z", "HDPE": "수소리치외층",
            "LiH": "수소리치외층", "B4C": "B4C외층"}.get(outer, "기타")


def holm(pvals):
    """Holm 보정: 입력 배열의 원소 순서를 유지한 보정 p 배열."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    m = len(p)
    prev = 0.0
    for rank, idx in enumerate(order):
        v = (m - rank) * p[idx]
        prev = max(prev, v)
        adj[idx] = min(prev, 1.0)
    return adj


def rev_cfg(cfg):
    """P_X-Y_rr → P_Y-X_rr (동일 재료·동일 질량비, 순서 반전)."""
    if not isinstance(cfg, str) or not cfg.startswith("P_"):
        return None
    body = cfg[2:]
    if "_" not in body:
        return None
    xy, rr = body.rsplit("_", 1)
    if "-" not in xy:
        return None
    a, b = xy.split("-")
    return f"P_{b}-{a}_{rr}"


print("=" * 74)
print("과업 A-1. T17 런 내역 (출처: t17/t17_runs.csv, geant4/results_g4t17.csv,")
print("          t17/t17_analysis_stage1.csv, t17/T17_판정기준.md §3)")
print("=" * 74)

runs = pd.read_csv(T17 / "t17_runs.csv")
g17 = pd.read_csv(GEO / "results_g4t17.csv")
ana = pd.read_csv(T17 / "t17_analysis_stage1.csv")
plan = pd.read_csv(T17 / "t17_plan.csv")

src_counts = runs["src"].value_counts().to_dict()
stage_counts = runs.groupby(["stage", "src"]).size().to_dict()
print(f"1-1. 매니페스트 런 수: {len(runs)}행  src 분할 = {src_counts}")
print(f"     stage×src = {stage_counts}")
res_src = {"cos": 0, "pen": 0}
res_src["cos"] = int(g17["tag"].str.contains("T17c").sum())
res_src["pen"] = int(g17["tag"].str.contains("T17p").sum())
print(f"     결과파일 행 수: {len(g17)}행  (cos 태그 T17c* = {res_src['cos']},"
      f" pen 태그 T17p* = {res_src['pen']})")

print("\n1-2. 셀별 입자 수 N (t17_runs.csv의 N 열, 결과 nEvents와 대조):")
for (cell, areal, src), sub in runs.groupby(["cell", "areal", "src"]):
    nset = sorted(sub["N"].unique())
    tags = sub["tag"]
    ev = g17.set_index("tag").reindex(tags)["nEvents"]
    nn = CELLNO = None
    print(f"     {cell} A{int(areal)} {src}: N={nset}"
          f"  cfg={sub['cfg'].nunique()} rep={sub['rep'].nunique()}"
          f"  결과nEvents 일치={bool((ev.values == sub['N'].values).all())}")

print("\n1-3. pen 대조 셀 (g1=-0.50_Rb=3.000, A10) 1·2위 — t17_analysis_stage1.csv:")
for _, r in ana.iterrows():
    if r["cell"] == "g1=-0.50_Rb=3.000" and r["areal"] == 10:
        print(f"     src={r['src']}: 1위={r['first']} d̄={r['dbar1']:.6e}"
              f"  2위={r['second']} d̄={r['dbar2']:.6e}"
              f"  상대차={r['rel_gap'] * 100:+.3f}%  z={r['z']:.3f}"
              f"  p={r['p']:.4f}  판정={r['verdict']}")
pen = ana[(ana["cell"] == "g1=-0.50_Rb=3.000") & (ana["areal"] == 10)
          & (ana["src"] == "pen")]
cos = ana[(ana["cell"] == "g1=-0.50_Rb=3.000") & (ana["areal"] == 10)
          & (ana["src"] == "cos")]
if len(pen) and len(cos):
    p1, c1 = pen.iloc[0], cos.iloc[0]
    print(f"     pen 1위 선량 / cos 1위 선량 = "
          f"{p1['dbar1'] / c1['dbar1']:.4f}  "
          f"(pen 1위={p1['first']}, cos 1위={c1['first']})")

print("\n1-4. §3 Holm 보정 — cos 셀 p값(단측, stage1 CSV p 열)에 적용:")
ca = ana[ana["src"] == "cos"].copy()
ca["p"] = pd.to_numeric(ca["p"], errors="coerce")
REGION = {
    ("g1=-0.50_Rb=3.000", 10): "경질", ("g1=-0.50_Rb=3.000", 20): "경질",
    ("g1=+1.50_Rb=1.845", 10): "경질", ("g1=+1.50_Rb=1.845", 20): "경질",
    ("g1=+2.50_Rb=3.000", 10): "경질", ("g1=+2.50_Rb=3.000", 20): "경질",
    ("g1=+1.00_Rb=0.430", 10): "경계인접", ("g1=+1.00_Rb=0.698", 20): "경계인접",
    ("g1=+2.50_Rb=1.135", 10): "경계인접", ("g1=+2.50_Rb=1.135", 20): "경계인접",
}
ca["region"] = [REGION[(c, a)] for c, a in zip(ca["cell"], ca["areal"])]
ca["p_holm_10"] = holm(ca["p"].values)
for reg, sub in ca.groupby("region"):
    ca.loc[sub.index, "p_holm_region"] = holm(sub["p"].values)
ca["cellno"] = [NOCELL[(c, a)] for c, a in zip(ca["cell"], ca["areal"])]
for _, r in ca.sort_values("cellno").iterrows():
    print(f"     Cell{r['cellno']:>2} {r['cell']} A{int(r['areal'])}"
          f" [{r['region']}]: p={r['p']:.4f}  "
          f"Holm(10셀)={r['p_holm_10']:.4f}  "
          f"Holm(영역내)={r['p_holm_region']:.4f}  판정={r['verdict']}")
print("     ※ §3 원문: '영역 또는 계열 주장을 여러 셀의 p값으로 묶어 판정할 때")
print("        Holm 보정' — 셀 단위 판정에는 미적용(12/4 정정 확정). 위 값은")
print("        영역/계열 주장용 참고치.")

print()
print("=" * 74)
print("과업 A-2. T17 전체 vs T17b 부분집합")
print("=" * 74)

x = pd.read_csv(T17 / "t17x_runs.csv")
gx = pd.read_csv(GEO / "results_g4t17x.csv")
t17b = x[x["tier"] == "T17b"].merge(
    gx[["tag", "dose_Gy_per_primary", "dose_Gy_sigma",
        "edep_primary_MeV", "edep_secondary_MeV", "nEvents"]],
    on="tag", how="inner")

ncfg = t17b.groupby(["cell", "areal"])["cfg"].nunique()
print("2-a. T17b 구성 수 (980런 = Σ ncfg×10):")
tot = 0
for (c, a), n in ncfg.items():
    tot += n * 10
    flag = "  ← 9구성(합집합 9개만)" if n == 9 else ""
    print(f"     {c} A{int(a)}: {n}구성 ×10rep{flag}")
print(f"     Σ = {tot}런 (매니페스트 T17b 행 수 = {len(t17b)})")
print("     9구성 사유: '명목 상위5 + 계열대표 ≤5' 합집합이 9개였던 셀")

fam_all = pd.read_csv(T17 / "t17_family_all.csv")
fam_sens = pd.read_csv(T17 / "t17b_family_sens.csv")
print("\n2-b. 계열 차이: T17 전체구성(2rep) vs T17b 부분집합(10rep, df=9):")
fm = fam_all.merge(fam_sens, on=["cell", "areal"], how="outer")
for _, r in fm.iterrows():
    cellno = NOCELL.get((r["cell"], r["areal"]), "?")
    print(f"     Cell{cellno:>2} {r['cell']} A{int(r['areal'])}: "
          f"T17전체 rel={r['rel'] * 100:+.2f}% (z={r['z']:.2f})  |  "
          f"T17b G_F={r['relm'] * 100:+.2f}% "
          f"[{r['lo'] * 100:+.2f}%, {r['hi'] * 100:+.2f}%]")

print("\n2-c. T17b 10회 평균 실제 순위 (1위·2위·상위5) + Cell5 T17c:")
piv_all = {}
for (cell, areal), sub in t17b.groupby(["cell", "areal"]):
    piv = sub.pivot_table(index="cfg", columns="rep",
                          values="dose_Gy_per_primary", aggfunc="mean")
    piv = piv.dropna()
    dbar = piv.mean(axis=1).sort_values()
    piv_all[(cell, areal)] = piv
    cellno = NOCELL.get((cell, areal), "?")
    top5 = ", ".join(f"{i + 1}.{c}({v:.3e})"
                     for i, (c, v) in enumerate(dbar.head(5).items()))
    print(f"     Cell{cellno:>2} {cell} A{int(areal)}: {top5}")

gc = pd.read_csv(GEO / "results_g4t17c.csv")
c5 = gc.copy()
c5["cfg"] = c5["tag"].str.extract(r"__A\d+_(.+)__T17c_r\d+")
db5 = c5.groupby("cfg")["dose_Gy_per_primary"].mean().sort_values()
print("     Cell5 T17c(N=2e6×10rep): "
      + ", ".join(f"{i + 1}.{c}({v:.3e})"
                  for i, (c, v) in enumerate(db5.items())))

print("\n2-d. G_L 계산 방식 검증 (t17b_tost_sens.csv relm/lo/hi vs 두 정의):")
sens = pd.read_csv(T17 / "t17b_tost_sens.csv")
print("     정의A = (mean D2 − mean D1)/mean D1   [stepB37 124-131행: 반복별")
print("             차 dd=D2,k−D1,k 의 평균 m, rel(m)=m/dbar[a]]")
print("     정의B = mean_k((D2,k − D1,k)/D1,k)    [반복별 상대차의 평균]")
hdr = f"     {'셀 A':26s} {'쌍':5s} {'CSV relm':>10s} {'정의A':>10s} {'정의B':>10s} {'A−CSV':>9s}"
print(hdr)
maxdiff = 0.0
for (cell, areal), sub in sens.groupby(["cell", "areal"]):
    piv = piv_all[(cell, areal)]
    dbar = piv.mean(axis=1)
    rank = dbar.sort_values()
    for _, r in sub.iterrows():
        k = int(r["pair"].split("-")[0]) - 1
        a, b = rank.index[k], rank.index[k + 1]
        dd = piv.loc[b] - piv.loc[a]
        defA = dd.mean() / dbar[a]
        defB = ((piv.loc[b] - piv.loc[a]) / piv.loc[a]).mean()
        diff = abs(defA - r["relm"])
        maxdiff = max(maxdiff, diff)
        if r["pair"] == "1-2":
            print(f"     {cell} A{int(areal):>2} {r['pair']:>4} "
                  f"{r['relm']:+10.5f} {defA:+10.5f} {defB:+10.5f} "
                  f"{defA - r['relm']:+9.2e}")
print(f"     전 행에서 |정의A − CSV relm| 최대 = {maxdiff:.3e} "
      f"→ relm = 반복차 평균/평균(정의A) 확인")

print("\n2-e. Cell5(+2.50_3.000@A10) SE2 vs s10 재검산:")
sub = runs[(runs["cell"] == "g1=+2.50_Rb=3.000") & (runs["areal"] == 10)
           & (runs["src"] == "cos")]
d17 = g17.set_index("tag").reindex(sub["tag"])
d17 = pd.concat([sub.reset_index(drop=True)[["cfg", "rep"]],
                 d17.reset_index(drop=True)], axis=1)
pv17 = d17.pivot_table(index="cfg", columns="rep",
                       values="dose_Gy_per_primary")
sv17 = d17.pivot_table(index="cfg", columns="rep",
                       values="dose_Gy_sigma")
a1, a2 = "P_LiH-HDPE_5050", "S_LiH"
d1, d2 = pv17.loc[a1].mean(), pv17.loc[a2].mean()
sig_ind = math.sqrt((sv17.loc[a1] ** 2).mean() + (sv17.loc[a2] ** 2).mean())
SE2_ind = sig_ind / math.sqrt(2)          # 2회 평균의 SE (독립 σ 모형)
shat_reg = (pv17.loc[a2] - pv17.loc[a1]).std(ddof=1) / math.sqrt(2)
print(f"     등록(T17 2rep): {a1}={d1:.6e} vs {a2}={d2:.6e}")
print(f"     Δ={abs(d2 - d1) / d1 * 100:+.2f}%   "
      f"독립σ모형 SE2 = σ̂/√2 = {SE2_ind:.3e}  "
      f"(σ̂_diff={sig_ind:.3e})")
print(f"     반복2 쌍차 sd/√2 = {shat_reg:.3e}  (df=1)")
c5["rep"] = c5["tag"].str.extract(r"__T17c_r(\d+)").astype(int)
c5p = c5.pivot_table(index="cfg", columns="rep",
                     values="dose_Gy_per_primary", aggfunc="mean")
dd10 = c5p.loc[a2] - c5p.loc[a1]
s10 = dd10.std(ddof=1)
print(f"     T17c(10rep): 쌍별 차 sd s10 = {s10:.3e}  "
      f"이론 SE2 = s10/√2 = {s10 / math.sqrt(2):.3e}  "
      f"실측 SE10 = s10/√10 = {s10 / math.sqrt(10):.3e}")
print(f"     비율: s10/σ̂_diff = {s10 / sig_ind:.2f}  "
      f"(s10/√2)/(독립SE2) = {(s10 / math.sqrt(2)) / SE2_ind:.2f}")

print("\n2-f. 셀별 1위 대비 '수소 외층 + 비수소 내층' 혼합 구성 선량비 (T17 전체):")
MIX = lambda c: (isinstance(c, str) and c.startswith("P_")
                 and c.split("_")[1].split("-")[0] in ("HDPE", "LiH")
                 and c.split("_")[1].split("-")[1] in ("W", "Al", "B4C"))
for (cell, areal), sub in runs[runs["src"] == "cos"].groupby(["cell", "areal"]):
    dd = g17.set_index("tag").reindex(sub["tag"])
    d = pd.concat([sub.reset_index(drop=True)[["cfg"]],
                   dd.reset_index(drop=True)[["dose_Gy_per_primary"]]],
                  axis=1)
    mu = d.groupby("cfg")["dose_Gy_per_primary"].mean().sort_values()
    win = mu.index[0]
    cellno = NOCELL[(cell, areal)]
    line = [f"     Cell{cellno:>2} A{int(areal)} 1위={win}: "]
    for c in mu.index:
        if MIX(c):
            line.append(f"{c}={mu[c] / mu[win] - 1:+.2%}")
    print(" ".join(line) if len(line) > 1 else line[0] + " (혼합구성 없음)")

print()
print("=" * 74)
print("과업 A-3. 층 순서 반전 쌍 비교 + 2차 입자 기여")
print("=" * 74)

print("3-1. 동일 재료·동일 질량비 순서 반전 쌍 (cos / pen 별):")
files = {"T17(2rep cos+pen)": GEO / "results_g4t17.csv",
         "T17b(10rep)": GEO / "results_g4t17x.csv",
         "T17c(10rep)": GEO / "results_g4t17c.csv",
         "results_g4(T1~T8·이벤트)": GEO / "results_g4.csv",
         "results_g41": GEO / "results_g41.csv",
         "results_g42": GEO / "results_g42.csv",
         "results_g43": GEO / "results_g43.csv"}
for label, fp in files.items():
    if not fp.exists():
        continue
    d = pd.read_csv(fp)
    if "dose_Gy_per_primary" not in d.columns:
        continue
    # layerFile 경로에서 구성명 추출 (태그 구조가 파일마다 달라 더 견고)
    d["cfg"] = d["layerFile"].str.extract(r"layers_(?:A\d+_)?(.+)\.txt")[0]
    d["rev"] = d["cfg"].map(rev_cfg)
    have = set(d["cfg"])
    sub = d[d["rev"].isin(have) & d["cfg"].str.startswith("P_")].copy()
    if not len(sub):
        print(f"\n[{label}] 반전 쌍 없음")
        continue
    # 스펙트럼·입사방식 추출 (태그 구조: 스펙__A10_구성[_pen]__T17cr1 등)
    d["spec"] = d["tag"].str.split("__").str[0]
    d["src"] = np.select(
        [d["tag"].str.contains("_pen"), d["tag"].str.contains("_cos"),
         d["tag"].str.contains("T17x"), d["tag"].str.contains("T17c")],
        ["pen", "cos", "cos", "cos"], default="기본(iso)")
    key = ["spec", "areal_gcm2", "src"]
    if "rep" in label.lower():
        pass
    g = d.groupby(key + ["cfg"], dropna=False).agg(
        d=("dose_Gy_per_primary", "mean"),
        s=("dose_Gy_sigma", lambda v: math.sqrt((v ** 2).sum()) / len(v)),
        n=("dose_Gy_per_primary", "size")).reset_index()
    g["rev"] = g["cfg"].map(rev_cfg)
    pairs = []
    used = set()
    for _, r1 in g.iterrows():
        if r1["cfg"] in used:
            continue
        m = g[(g["spec"] == r1["spec"]) & (g["areal_gcm2"] == r1["areal_gcm2"])
              & (g["src"] == r1["src"]) & (g["cfg"] == r1["rev"])]
        if not len(m):
            continue
        r2 = m.iloc[0]
        if r1["cfg"] < r1["rev"]:
            a, b = r1, r2
        else:
            a, b = r2, r1
        used.update([a["cfg"], b["cfg"]])
        if a["d"] <= 0 or b["d"] <= 0:
            continue
        ratio = b["d"] / a["d"]
        sr = ratio * math.sqrt((a["s"] / a["d"]) ** 2 + (b["s"] / b["d"]) ** 2)
        pairs.append(dict(spec=a["spec"], areal=a["areal_gcm2"], src=a["src"],
                          fwd=a["cfg"], rev=b["cfg"], ratio=ratio, sr=sr,
                          na=a["n"], nb=b["n"]))
    pdf = pd.DataFrame(pairs)
    print(f"\n[{label}] 반전 쌍 {len(pdf)}개 — D(역)/D(정) 선량비 (반복 평균):")
    if not len(pdf):
        continue
    for (spec, areal, src), p2 in pdf.groupby(["spec", "areal", "src"]):
        print(f"  {spec} A{int(areal)} {src}:")
        for _, r in p2.iterrows():
            print(f"    {r['rev']}/{r['fwd']} = {r['ratio']:.4f}±{r['sr']:.4f}")

print("\n3-2. 2차 입자 기여 열 존재 여부 (results_g4*.csv 스키마):")
cols = pd.read_csv(GEO / "results_g4t17.csv", nrows=1).columns.tolist()
print(f"     열 목록: {cols}")
need = ["n_neutron_per_primary", "mean_neutron_E_MeV",
        "n_gamma_per_primary", "mean_gamma_E_MeV",
        "edep_primary_MeV", "edep_secondary_MeV"]
print(f"     필요 열 존재: {all(c in cols for c in need)}")
print("     → 팬텀 진입 중성자/감마 수·평균에너지: 추출 가능")
print("     → 2차 입자 선량 분율: edep_secondary_MeV/edep_MeV_per_primary")
print("       (SteppingAction.cc 28-31행: ParentID==0 구분)")
t17d = pd.read_csv(GEO / "results_g4t17.csv")
chk = (t17d["edep_primary_MeV"] + t17d["edep_secondary_MeV"]
       - t17d["edep_MeV_per_primary"]).abs()
print(f"     prim+sec−total 최대 잔차 = {chk.max():.3e} MeV (분리 정합)")
frac = t17d["edep_secondary_MeV"] / t17d["edep_MeV_per_primary"]
print(f"     2차 분율 범위(T17): {frac.min():.3f} ~ {frac.max():.3f}"
      f"  중앙 {frac.median():.3f}")

print("\n과업 A-4. 재현성 파라미터 — 소스 직독 결과는 보고서 본문에 파일:행 병기")
print("     (스크립트 외 수작업 추출 항목)")
print("\n끝.")
