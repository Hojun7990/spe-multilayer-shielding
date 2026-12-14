# -*- coding: utf-8 -*-
"""stepB34: T16b idx47-53 깊이빈 평가 — t17/T17_판정기준.md §5 절차 구현.

- 6조건(2사건×3차폐): OLTARIS slab 선량 ÷ G4 0-1 mm 빈 선량(규약B 정규화
  D[mGy] = d[Gy/primary] × F(>1 MeV) × A_src(1e4 cm²) × 1e3)
  중앙값 0.8-1.25 → "차이는 평가 깊이로 설명됨"
- 정합 확인: bin0 선량 ÷ 전체슬랩 평균 선량 vs 규약B 비(1.5-2.1)
- idx53: 4 m² vs 1 m² 면적 — 측면 산란 누출 = 1 − 4×(d_4m2/d_1m2)
사용: python scripts/stepB34_t16b_depth.py [results_dir]
"""
import sys
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "geant4" / "archive-1796272331151"

F = {"GLE05_Feb1956": 4.803995e9, "GLE10_Nov1960": 2.310194e10}   # >1MeV 플루언스
OLT = {("GLE05_Feb1956", "S_Al"): 249.5204,
       ("GLE05_Feb1956", "S_HDPE"): 183.3729,
       ("GLE05_Feb1956", "P_HDPE-B4C_5050"): 203.8,
       ("GLE10_Nov1960", "S_Al"): 153.6481,
       ("GLE10_Nov1960", "S_HDPE"): 96.14,
       ("GLE10_Nov1960", "P_HDPE-B4C_5050"): 110.2}
A_SRC = 1e4  # cm² (규약B)

dep = pd.read_csv(RES / "results_g4t16_depth.csv")
main = pd.read_csv(RES / "results_g4t16.csv")
main = main.set_index("tag")

def split(tag):
    ev, rest = tag.split("__", 1)
    cfg = rest.replace("_slabpen", "").replace("_pen_area4m2", "")
    return ev, cfg

dep["ev"], dep["cfg"] = zip(*dep["tag"].map(split))
b0 = dep[(dep["bin"] == 0) & dep["tag"].str.endswith("slabpen")
         ].set_index(["ev", "cfg"]).sort_index()

rows = []
for (ev, cfg), olt in OLT.items():
    tag = f"{ev}__{cfg}_slabpen"
    d0 = b0.loc[(ev, cfg), "dose_Gy_per_primary"]
    s0 = b0.loc[(ev, cfg), "dose_Gy_sigma"]
    D0 = d0 * F[ev] * A_SRC * 1e3           # mGy
    sD0 = s0 * F[ev] * A_SRC * 1e3          # σ(D0) [mGy]
    r = olt / D0
    sr = r * (s0 / d0)                       # σ(r) — OLT를 고정값 취급
    davg = main.loc[tag, "dose_Gy_per_primary"]
    depth_ratio = d0 / davg                  # bin0 ÷ 전체평균
    rows.append(dict(event=ev, cfg=cfg, d0=d0, s0=s0, D0_mGy=D0,
                     sD0_mGy=sD0, olt_mGy=olt, olt_over_g4bin0=r,
                     sig_ratio=sr, davg=davg, bin0_over_avg=depth_ratio))
    print(f"{ev:15s} {cfg:18s} bin0={d0:.4e} → D0={D0:8.2f}±{sD0:.2f} mGy  "
          f"OLT={olt:7.2f}  OLT/G4(0-1mm)={r:.3f}±{sr:.3f}  "
          f"bin0/전체평균={depth_ratio:.3f}")

res = pd.DataFrame(rows)
med = res["olt_over_g4bin0"].median()
print(f"\n[§5 판정] 6조건 OLT/G4(0-1mm) 중앙값 = {med:.3f}")
verdict = ("차이는 평가 깊이로 설명됨" if 0.8 <= med <= 1.25
           else "대부분 설명, 잔차 보고" if med <= 1.5
           else "미설명 — 정규화·물리모형 재감사" if med > 1.5
           else "Geant4가 더 높음 — 원인 보고")
print(f"  → {verdict}  (범위 {res['olt_over_g4bin0'].min():.3f}"
      f"–{res['olt_over_g4bin0'].max():.3f})")
print(f"\n[정합] bin0/전체슬랩평균: {res['bin0_over_avg'].min():.2f}"
      f"–{res['bin0_over_avg'].max():.2f}  (규약B 비 1.5–2.1 대조)")

# idx53: 4 m² 대비 1 m²
d1 = b0.loc[("GLE10_Nov1960", "S_Al"), "dose_Gy_per_primary"] if True else None
a1 = dep[(dep["tag"] == "GLE10_Nov1960__S_Al_slabpen") & (dep["bin"] == 0)]
a4 = dep[(dep["tag"] == "GLE10_Nov1960__S_Al_pen_area4m2") & (dep["bin"] == 0)]
r4 = a4["dose_Gy_per_primary"].iloc[0] / a1["dose_Gy_per_primary"].iloc[0]
print(f"\n[idx53] bin0(4m²)/bin0(1m²) = {r4:.4f}  "
      f"(면적보정 ×4 = {4*r4:.4f})  → 측면 산란 누출 ≈ {(1-4*r4)*100:.1f}%")

res.to_csv(ROOT / "t17" / "t16b_depth_eval.csv", index=False)
print("\n저장: t17/t16b_depth_eval.csv")
