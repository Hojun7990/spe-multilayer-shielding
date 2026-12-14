#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""stepB28_var_ratio.py — 6차 지시서 과업1: 구성 간 차이의 실측 분산.

시드 대조 32셀에서 같은 (cell,cfg) 쌍이 seedA(기본)·seedB 두 번 관측됨.
쌍 (i,j)의 선량 차이 Δ_ij를 두 seed에서 구하면
  Var_emp(Δ) = (Δ_A − Δ_B)² / 2        (실측)
  Var_mod(Δ) = σ_i² + σ_j²             (독립 σ 모형)
분산비 VR = Var_emp / Var_mod 를 셀 유형(전부 비영/경계 인접/포화)과
구성 쌍 유형(같은 계열/다른 계열)으로 나누어 중앙값·범위를 보고.

이어서 5차 과업3의 셀별 1·2위 격차 z를 z/√VR로 재계산해 |z|≥2 셀 수를
A10/A20에 보고한다(분산비는 셀 유형별 중앙값 적용 — 명시).
판정: 유의 셀 < 5% → "셀별 1위 구성은 현 통계에서 구분되지 않는다" 확정.
"""
import os
import sys
from itertools import combinations

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---- 재료 계열 정의 (원고 구분 그대로, 명시) ----
# 단층 수소리치: S_HDPE, S_LiH
# 단층 비수소:  S_Al, S_B4C, S_W
# graded-Z(고Z 외층 이층): P_W-*, P_Al-*
# 수소리치 외층 이층:    P_HDPE-*, P_LiH-*
# B4C 외층 이층:         P_B4C-*
# 삼층:                  T_*
def family(cfg):
    if not isinstance(cfg, str):
        return "기타"
    if cfg.startswith("T_"):
        return "삼층"
    if cfg.startswith("S_"):
        return "단층수소리치" if cfg in ("S_HDPE", "S_LiH") else "단층비수소"
    outer = cfg.split("_")[1].split("-")[0]
    return {"W": "graded-Z", "Al": "graded-Z", "HDPE": "수소리치외층",
            "LiH": "수소리치외층", "B4C": "B4C외층"}.get(outer, "기타")


def cell_class(maps, nz_full):
    """셀 유형: 전체 지도 비영률 기준 (A10 관측치)."""
    out = {}
    for cell in maps:
        f = nz_full.get(cell, np.nan)
        if not np.isfinite(f):
            out[cell] = "미상"
        elif f >= 1.0:
            out[cell] = "전부비영"
        elif f <= 0.0:
            out[cell] = "포화"
        else:
            out[cell] = "경계인접"
    return out


def main():
    from stepB21_g2_pvalue import load_maps
    from stepA16_secondary import obs_runs
    maps = load_maps()

    # 전체 지도의 셀별 비영률(A10, 전체 구성)로 셀 유형 분류
    o = obs_runs(10.0)
    nz_full = o.groupby("cell").nz.mean().to_dict()
    cls = cell_class(maps, nz_full)

    rows = []
    for cell, mm in maps.items():
        if "5.5" not in mm or "seedB" not in mm:
            continue
        c = mm["5.5"].index.intersection(mm["seedB"].index)
        a = mm["5.5"].loc[c]
        b = mm["seedB"].loc[c]
        da, sa = a.dose_Gy_per_primary, a.dose_Gy_sigma
        db, sb = b.dose_Gy_per_primary, b.dose_Gy_sigma
        for i, j in combinations(c, 2):
            dA = da[i] - da[j]
            dB = db[i] - db[j]
            var_emp = (dA - dB) ** 2 / 2
            var_modA = sa[i] ** 2 + sa[j] ** 2   # seedA σ
            var_modB = sb[i] ** 2 + sb[j] ** 2   # seedB σ
            if var_modA <= 0 and var_modB <= 0:
                continue
            rows.append(dict(
                cell=cell, cls=cls[cell], i=i, j=j,
                samefam=family(i) == family(j),
                var_emp=var_emp, var_modA=var_modA, var_modB=var_modB,
                dA=dA, dB=dB))
    d = pd.DataFrame(rows)
    d["vrA"] = d.var_emp / d.var_modA
    d["vrB"] = d.var_emp / d.var_modB
    d["vr_med"] = d.var_emp / ((d.var_modA + d.var_modB) / 2)

    print("=== (1) 쌍 차이 분산: 실측 vs 독립-σ 모형 ===")
    print(f"유효 쌍 수: {len(d)}  (셀 {d.cell.nunique()})")
    for cname in ("전부비영", "경계인접", "포화", "미상"):
        s = d[d.cls == cname]
        if not len(s):
            continue
        print(f"\n[{cname}] n={len(s)}쌍 (셀 {s.cell.nunique()})")
        for col, lab in [("vrA", "seedA σ 기준"), ("vrB", "seedB σ 기준"),
                         ("vr_med", "양쪽 중간")]:
            print(f"  {lab}: 분산비 중앙 {s[col].median():.3f}  "
                  f"IQR {s[col].quantile(.25):.3f}–"
                  f"{s[col].quantile(.75):.3f}  "
                  f"범위 {s[col].min():.3f}–{s[col].max():.3f}")
        for sf, lab in [(True, "같은 계열"), (False, "다른 계열")]:
            ss = s[s.samefam == sf]
            if len(ss):
                print(f"    {lab}: 중앙 {ss.vr_med.median():.3f} "
                      f"(n={len(ss)})")

    # ---- (2) 5차 z 재계산 ----
    print("\n=== (2) 분산비 반영한 5차 z 재계산 ===")
    from stepB27_claim_audit import winner_gap, load
    r = load()
    # 셀 유형별 중앙 분산비 (전체 지도 비영률로 분류)
    vr_by_class = {c: d[d.cls == c].vr_med.median() for c in
                   ("전부비영", "경계인접", "포화")}
    vr_all = d.vr_med.median()
    print("셀 유형별 적용 분산비(중앙): "
          + ", ".join(f"{k}={v:.3f}" for k, v in vr_by_class.items())
          + f" | 전체 단일={vr_all:.3f}")

    nzA = {A: obs_runs(A).groupby("cell").nz.mean().to_dict()
           for A in (10.0, 20.0)}
    for A in (10.0, 20.0):
        gr = r[r.cell.str.match(r"^g1=[+-][0-9.]+_Rb=[0-9.]+$", na=False)
               & np.isclose(r.areal_gcm2, A)]
        n0 = n1 = n2 = n_sat = 0
        for cell, sub in gr.groupby("cell"):
            g = winner_gap(sub)
            if g is None:
                continue
            f = nzA[A].get(cell, np.nan)
            cname = ("전부비영" if f >= 1 else
                     "포화" if f <= 0 else "경계인접")
            if g["sat"]:
                n_sat += 1
                continue
            vr = vr_by_class.get(cname, vr_all)
            if not np.isfinite(vr) or vr <= 0:
                vr = vr_all
            z1 = g["z"] / np.sqrt(vr)   # 분산비 반영
            z0 = g["z"]
            n0 += z0 >= 2
            n1 += z1 >= 2
            n2 += 1
        tot = n2 + n_sat
        print(f"A{int(A)}: 비포화 {n2}셀(포화 {n_sat}) — "
              f"|z|≥2: 보정 전 {n0} / 분산비 반영 {n1} "
              f"({n1 / max(tot, 1) * 100:.1f}% of {tot})")


if __name__ == "__main__":
    main()
