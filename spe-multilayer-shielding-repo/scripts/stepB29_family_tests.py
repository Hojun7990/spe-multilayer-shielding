#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""stepB29_family_tests.py — 6차 지시서 과업2: 재료 계열 수준 집계 검정.

계열 정의(원고 구분):
  단층수소리치 = S_HDPE, S_LiH
  단층비수소   = S_Al, S_B4C, S_W
  graded-Z     = P_W-*, P_Al-*        (고Z 외층 이층)
  수소리치외층 = P_HDPE-*, P_LiH-*    (이층 수소리치 조합)
  B4C외층      = P_B4C-*
  삼층         = T_*
셀의 계열 대표값 = 계열 구성 선량의 **평균**(최솟값 금지).

검정:
  첫째 — 계열 쌍별 셀 단위 부호 차이: 부호 검정 + Wilcoxon 부호 순위
        (+ z-합성: 셀별 z=Δ/σ_Δ를 Stouffer 결합. σ_Δ는 모형 σ와
         과업1 분산비 보정 σ 두 가지로 — 보정 전후 p 병기)
  둘째 — 원고 p27 세 가설 (해당 영역 셀만, Holm 보정):
        H1 최경질(γ1≤+0.5, Rb≥1.135): 수소리치외층 우세
        H2 큰γ1·큰Rb(γ1≥+2.5, Rb≥1.135): W 외층(graded-Z 중 W만) 우세
        H3 중간대(나머지, 비영 셀): 단층비수소+B4C외층 우세
  셋째 — Table 4 "삼층≥이층" 부호 검정 (포화 행 제외, 제외 수 명시)

판정: Holm 보정 후 p<0.05 → "집계 수준에서 유의". p≥0.05 →
"검출되지 않음" + 검정력 80% 최소 검출 효과(Δ의 셀간 표준편차 기반).
"""
import os
import sys
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon, norm, ttest_1samp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stepA16_secondary import obs_runs
from stepB28_var_ratio import family
from stepB27_claim_audit import load

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

VR = {"전부비영": 0.418, "경계인접": 1.000, "포화": 1.000}   # 과업1 중앙 분산비
FAMS = ["단층수소리치", "단층비수소", "graded-Z", "수소리치외층",
        "B4C외층", "삼층"]


def fam_means(sub):
    """셀 하나의 계열 평균 선량·σ → dict fam→(mean, sigma_mean, n)."""
    sub = sub.copy()
    sub["fam"] = sub.cfg.map(family)
    out = {}
    for f, g in sub.groupby("fam"):
        dd, ss = g.dose_Gy_per_primary, g.dose_Gy_sigma
        # 계열 평균의 σ: 독립 σ 모형
        sm = np.sqrt((ss ** 2).mean() / len(g)) if len(g) else np.nan
        out[f] = (dd.mean(), sm, len(g))
    return out


def pair_tests(diffs, zs_mod, zs_adj, label, vr):
    """한 쌍의 검정 모음 출력."""
    diffs = np.asarray(diffs)
    n = len(diffs)
    if n < 3:
        print(f"  {label}: 셀 n={n} — 부족")
        return None
    k = int((diffs < 0).sum())
    p_sign = binomtest(min(k, n - k), n, 0.5).pvalue
    try:
        p_wil = wilcoxon(diffs).pvalue
    except ValueError:
        p_wil = np.nan
    t = ttest_1samp(diffs, 0)
    zm = np.asarray(zs_mod); za = np.asarray(zs_adj)
    fin = np.isfinite(zm)
    p_st_m = 2 * (1 - norm.cdf(abs(zm[fin].sum() / np.sqrt(fin.sum())))) \
        if fin.any() else np.nan
    p_st_a = 2 * (1 - norm.cdf(abs(za[fin].sum() / np.sqrt(fin.sum())))) \
        if fin.any() else np.nan
    # 검출 가능 최소 효과 (검정력 80%, α=0.05 양측, t 근사)
    sd = diffs.std(ddof=1)
    mde = (norm.ppf(0.975) + norm.ppf(0.8)) * sd / np.sqrt(n)
    med_r = np.median(np.abs(diffs))  # 효과 크기 보조
    print(f"  {label}: n={n}셀 부호 {k}/{n} p={p_sign:.4f}  "
          f"Wilcoxon p={p_wil:.4f}  t p={t.pvalue:.4f}  "
          f"Stouffer p: σ모형 {p_st_m:.4f} / VR보정 {p_st_a:.4f}  "
          f"| MDE80≈{mde:.2e}")
    return dict(n=n, sign=k, p_sign=p_sign, p_wil=p_wil,
                p_t=t.pvalue, p_st_m=p_st_m, p_st_a=p_st_a, mde=mde)


def collect_cells(A):
    r = load()
    gr = r[r.cell.str.match(r"^g1=[+-][0-9.]+_Rb=[0-9.]+$", na=False)
           & np.isclose(r.areal_gcm2, A)]
    gr = gr[~gr.tag.str.contains(
        r"_hiN|_hiNb|_N\d|_seedB|_g2|_cos|_beam|_N500k", regex=True)]
    nz = obs_runs(A).groupby("cell").nz.mean().to_dict()
    cells = {}
    for cell, sub in gr.groupby("cell"):
        fm = fam_means(sub)
        if len(fm) < 2:
            continue
        g1 = float(cell.split("_")[0][3:])
        rb = float(cell.split("Rb=")[1])
        f = nz.get(cell, np.nan)
        cls = ("전부비영" if f >= 1 else "포화" if f <= 0 else "경계인접")
        cells[cell] = dict(fm=fm, g1=g1, rb=rb, cls=cls, nz=f)
    return cells


def test_pair(cells, fx, fy, sel, label, vrmap):
    diffs, zm, za = [], [], []
    for cell, c in cells.items():
        if not sel(c):
            continue
        fm = c["fm"]
        if fx not in fm or fy not in fm:
            continue
        mx, sx, _ = fm[fx]
        my, sy, _ = fm[fy]
        diffs.append(mx - my)
        sd = np.hypot(sx, sy)
        if sd > 0:
            zm.append((mx - my) / sd)
            za.append((mx - my) / (sd * np.sqrt(vrmap[c["cls"]])))
    return pair_tests(diffs, zm, za, label, vrmap)


def main():
    print("계열 정의: 단층수소리치=S_HDPE/S_LiH | 단층비수소=S_Al/S_B4C/S_W"
          " | graded-Z=P_W-*/P_Al-* | 수소리치외층=P_HDPE-*/P_LiH-*"
          " | B4C외층=P_B4C-* | 삼층=T_*")
    print("계열 대표값 = 계열 구성 선량 평균 (최솟값 아님)\n")

    for A in (10.0, 20.0):
        cells = collect_cells(A)
        ncls = pd.Series([c["cls"] for c in cells.values()]
                         ).value_counts().to_dict()
        print("=" * 72)
        print(f"A{int(A)}: 셀 {len(cells)} {ncls}")
        print("=" * 72)

        sel_all = lambda c: c["cls"] == "전부비영"
        print("\n[첫째] 계열 쌍 검정 (전부비영 셀)")
        for fx, fy in combinations(FAMS, 2):
            test_pair(cells, fx, fy, sel_all, f"{fx} − {fy}", VR)

        print("\n[둘째] p27 세 가설 + Holm")
        H = [
            ("H1 최경질: 수소리치외층 우세",
             ("수소리치외층", "graded-Z"),   # 우세 대상 vs 최강 대항군
             lambda c: c["g1"] <= 0.5 and c["rb"] >= 1.135
             and c["cls"] != "포화"),
            ("H2 큰γ1·큰Rb: graded-Z(W) 우세",
             ("graded-Z", "수소리치외층"),
             lambda c: c["g1"] >= 2.5 and c["rb"] >= 1.135
             and c["cls"] != "포화"),
            ("H3 중간대: 단층비수소+B4C외층 우세",
             ("단층비수소", "수소리치외층"),
             lambda c: not (c["g1"] <= 0.5 and c["rb"] >= 1.135)
             and not (c["g1"] >= 2.5 and c["rb"] >= 1.135)
             and c["cls"] != "포화"),
        ]
        pvals = []
        for lab, (fx, fy), sel in H:
            res = test_pair(cells, fx, fy, sel, lab, VR)
            pvals.append(res["p_wil"] if res else np.nan)
        # Holm 보정
        order = np.argsort(pvals)
        adj = np.empty(3)
        for rank, idx in enumerate(order):
            adj[idx] = min(1, pvals[idx] * (3 - rank))
        for i, (lab, _, _) in enumerate(H):
            verdict = ("유의" if adj[i] < 0.05
                       else "검출되지 않음")
            print(f"    {lab}: Wilcoxon p={pvals[i]:.4f} → Holm "
                  f"{adj[i]:.4f} → {verdict}")

    print("\n" + "=" * 72)
    print("[셋째] Table 4 부호 검정 (삼층 ≥ 이층)")
    r = load()
    spes = ["GLE05_Feb1956", "GLE10_Nov1960", "GLE24alt_Aug1972",
            "GLE25_Aug1972b", "GLE42_Sep1989", "GLE43_Oct1989",
            "GLE43_Oct1989_hiE", "GLE44_Oct1989b", "GLE45_Oct1989c",
            "GLE65_Oct2003", "GLE66_Oct2003b", "GLE67_Nov2003"]
    n_sat = k = n = 0
    for spe in spes:
        sub = r[(r.cell == spe) & np.isclose(r.areal_gcm2, 20.0)]
        s2 = sub[~sub.cfg.str.startswith("T_")
                 & ~sub.tag.str.contains(r"_hiN|_N\d|_seedB|_g2",
                                         regex=True)]
        s3 = sub[sub.cfg.str.startswith("T_")]
        if not len(s2) or not len(s3):
            continue
        d2 = s2.dose_Gy_per_primary.min()
        d3 = s3.dose_Gy_per_primary.min()
        if d2 <= 0 and d3 <= 0:
            n_sat += 1
            continue
        n += 1
        k += d3 > d2
    p = binomtest(min(k, n - k), n, 0.5).pvalue
    print(f"비포화 행 n={n}(포화 제외 {n_sat}), 3L>2L = {k}/{n} "
          f"→ 부호 검정 p={p:.4f}")


if __name__ == "__main__":
    main()
