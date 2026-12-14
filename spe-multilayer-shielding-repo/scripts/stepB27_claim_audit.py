#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""stepB27_claim_audit.py — 5차 지시서 과업3: 원고 "1위 구성" 주장의 통계 분류.

원고(docx, 읽기 전용)의 셀/영역별 "최적 구성" 주장을 데이터로 분류:
  (i)  유의 — 1·2위 선량 차이 ≥ 2σ_diff (σ_diff = sqrt(σ1²+σ2²), 독립-σ;
        동일 기본 시드 CRN으로 실제 차이 σ는 더 작을 수 있어 보수적)
  (ii) 잡음 내 — 차이 < 2σ_diff → 재표현 필요
  (iii) 판단 불가 — 1위 선량 0(포화) 등 자료 부족

검사 대상:
  A. Table 2 — 12 SPE × A10/20/30 최소 선량 구성 36건
  B. Fig.2/3 — (γ1,Rb) 격자 최적 구성장, 유의 격차 셀 비율
  C. Table 3 — _hiNz 고통계 재실행 6쌍의 "A wins/tie" 라벨 검증
  D. Table 4 — SPE별 최선 2층 vs 균등 3층 선량 차이 유의성
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(ROOT, "geant4", "results_g43.csv")

Z_SIG = 2.0   # 유의 판정 문턱


def load():
    r = pd.read_csv(CSV)
    r = r.drop_duplicates(subset=["tag", "areal_gcm2"], keep="first")
    m = r.tag.str.extract(r"^(.+?)__A?(?:10|20|30)?_?(S_|P_|T_)(.*)$")
    # 태그 = <cell>__A<areal>_<cfg> 또는 <cell>__<cfg>
    m2 = r.tag.str.extract(r"^(.+?)__(A\d+)_?(.+)$")
    cell = m2[0].where(m2[0].notna(), m[0])
    cfg = m2[2].where(m2[2].notna(), m[1] + m[2])
    r = r.assign(cell=cell, cfg=cfg)
    r["cfg"] = r.cfg.str.replace(r"_hiN[zbp]?$", "", regex=True)
    return r


SUFFIX = r"_hiN|_hiNz|_hiNb|_N\d|_seedB|_g2|_cos|_beam|_N500k"


def winner_gap(sub, excl_prefix=("T_",)):
    """1·2위 선량 차이의 유의성. 반환: dict 또는 None(후보 부족)."""
    sub = sub[~sub.tag.str.contains(SUFFIX, regex=True)]
    s = sub[~sub.cfg.str.startswith(tuple(excl_prefix))]
    s = s.drop_duplicates(subset=["cfg"], keep="first")
    s = s[["cfg", "dose_Gy_per_primary", "dose_Gy_sigma"]].dropna()
    s = s.sort_values("dose_Gy_per_primary")
    if len(s) < 2:
        return None
    d1, s1 = s.dose_Gy_per_primary.iloc[0], s.dose_Gy_sigma.iloc[0]
    d2, s2 = s.dose_Gy_per_primary.iloc[1], s.dose_Gy_sigma.iloc[1]
    sd = np.hypot(s1, s2)
    z = (d2 - d1) / sd if sd > 0 else np.inf
    return dict(w1=s.cfg.iloc[0], d1=d1, s1=s1, w2=s.cfg.iloc[1],
                d2=d2, s2=s2, z=z, sat=(d1 <= 0))


def main():
    r = load()

    print("=" * 72)
    print("A. Table 2 — SPE 앵커 × 면밀도 최소 선량 구성 유의성")
    print("=" * 72)
    spes = ["GLE05_Feb1956", "GLE10_Nov1960", "GLE24alt_Aug1972",
            "GLE25_Aug1972b", "GLE42_Sep1989", "GLE43_Oct1989",
            "GLE43_Oct1989_hiE", "GLE44_Oct1989b", "GLE45_Oct1989c",
            "GLE65_Oct2003", "GLE66_Oct2003b", "GLE67_Nov2003"]
    rows = []
    for spe in spes:
        for A in (10.0, 20.0, 30.0):
            sub = r[(r.cell == spe) & (np.isclose(r.areal_gcm2, A))]
            if not len(sub):
                sub = r[(r.tag.str.startswith(spe))
                        & (np.isclose(r.areal_gcm2, A))]
            g = winner_gap(sub)
            if g is None:
                rows.append((spe, A, "-", "-", np.nan, "자료없음"))
                continue
            if g["sat"]:
                cat = "(iii) 포화—순위 불가"
            elif g["z"] >= Z_SIG:
                cat = "(i) 유의"
            else:
                cat = "(ii) 잡음 내"
            rows.append((spe, A, g["w1"], g["w2"], g["z"], cat))
    t2 = pd.DataFrame(rows, columns=["SPE", "A", "1위", "2위", "z", "분류"])
    print(t2.to_string(index=False))
    print(f"\n분류 집계: "
          f"{t2.분류.value_counts().to_dict()}")

    print("\n" + "=" * 72)
    print("B. Fig.2/3 격자 지도 — 셀별 1·2위 격차 유의성")
    print("=" * 72)
    for A in (10.0, 20.0):
        gr = r[r.cell.str.match(r"^g1=[+-][0-9.]+_Rb=[0-9.]+$", na=False)
               & np.isclose(r.areal_gcm2, A)]
        n_sat = n_sig = n_noise = n_na = 0
        for cell, sub in gr.groupby("cell"):
            g = winner_gap(sub)
            if g is None:
                n_na += 1
            elif g["sat"]:
                n_sat += 1
            elif g["z"] >= Z_SIG:
                n_sig += 1
            else:
                n_noise += 1
        print(f"A{int(A)}: 셀 {n_sat+n_sig+n_noise+n_na} 중 포화 {n_sat}, "
              f"유의격차(≥{Z_SIG}σ) {n_sig}, 잡음 내 {n_noise}"
              + (f", 자료없음 {n_na}" if n_na else ""))

    print("\n" + "=" * 72)
    print("C. Table 3 — _hiNz 고통계 재실행 6쌍 검증")
    print("=" * 72)
    pairs = [
        ("g1=+0.50_Rb=0.163", "P_W-LiH_2575", "P_W-Al_2575", "A wins"),
        ("g1=+1.50_Rb=0.264", "P_Al-B4C_5050", "P_Al-B4C_7525", "tie"),
        ("g1=+2.00_Rb=0.264", "P_W-LiH_5050", "P_Al-W_7525", "A wins"),
        ("g1=+2.50_Rb=0.698", "P_W-Al_5050", "P_LiH-W_7525", "tie"),
        ("g1=+3.00_Rb=0.430", "P_Al-HDPE_7525", "P_Al-B4C_2575", "A wins"),
        ("g1=+3.50_Rb=1.135", "P_W-HDPE_2575", "P_W-HDPE_5050", "A wins"),
    ]
    print(f"{'cell':>22} {'A':>16} {'B':>16} {'z':>6}  "
          f"{'원고 라벨':>8} → 판정")
    for cell, ca, cb, label in pairs:
        hz = r[(r.cell == cell) & r.tag.str.endswith("_hiNb")]
        ra = hz[hz.cfg == ca]
        rb_ = hz[hz.cfg == cb]
        if not len(ra) or not len(rb_):
            print(f"{cell:>22} {ca:>16} {cb:>16} {'—':>6}  {label:>8} → 자료없음")
            continue
        da, sa = ra.dose_Gy_per_primary.iloc[0], ra.dose_Gy_sigma.iloc[0]
        db, sb = rb_.dose_Gy_per_primary.iloc[0], rb_.dose_Gy_sigma.iloc[0]
        z = abs(da - db) / np.hypot(sa, sb) if np.hypot(sa, sb) > 0 else np.inf
        sig = "유의" if z >= Z_SIG else ("동률(≤2σ)" if z <= Z_SIG else "?")
        n_hits = (ra.nEvents.iloc[0] if "nEvents" in ra else np.nan)
        print(f"{cell:>22} {ca:>16} {cb:>16} {z:6.2f}  {label:>8} → {sig} "
              f"(dA={da:.2e}±{sa:.1e}, dB={db:.2e}±{sb:.1e})")

    print("\n" + "=" * 72)
    print("D. Table 4 — 최선 2층 vs 균등 3층 (A20)")
    print("=" * 72)
    for spe in spes:
        sub = r[(r.cell == spe) & np.isclose(r.areal_gcm2, 20.0)]
        if not len(sub):
            sub = r[r.tag.str.startswith(spe)
                    & np.isclose(r.areal_gcm2, 20.0)]
        s2 = sub[~sub.cfg.str.startswith("T_")].sort_values(
            "dose_Gy_per_primary")
        s3 = sub[sub.cfg.str.startswith("T_")].sort_values(
            "dose_Gy_per_primary")
        if not len(s2) or not len(s3):
            print(f"  {spe}: 자료없음")
            continue
        d2, sg2 = s2.dose_Gy_per_primary.iloc[0], s2.dose_Gy_sigma.iloc[0]
        d3, sg3 = s3.dose_Gy_per_primary.iloc[0], s3.dose_Gy_sigma.iloc[0]
        if d2 <= 0 and d3 <= 0:
            print(f"  {spe}: 둘 다 포화(0) → 판단 불가")
            continue
        sd = np.hypot(sg2, sg3)
        z = abs(d3 - d2) / sd if sd > 0 else np.inf
        print(f"  {spe}: 2L {d2:.2e}±{sg2:.1e} vs 3L {d3:.2e}±{sg3:.1e} "
              f"→ z={z:.2f} {'유의' if z >= Z_SIG else '잡음 내'}")


if __name__ == "__main__":
    main()
