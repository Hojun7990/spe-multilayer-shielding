# -*- coding: utf-8 -*-
"""
stepA16_secondary.py — 과업 A-4: 2차 입자 항 s 추정.

f≈0(N·F_eff<0.1 → 1차 침적 기대 ~0) 조합의 관측 비영 비율에서
s = -ln(1-p_obs)/N 을 추정 → 1-exp(-N(F_eff+s)) 개선 정량화.
"""
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stepA14_feff import OUT_DIR, RESULTS_CSV, N_PRIMARIES
from stepA15_feff_compare import grid_only, boundary_pos


def obs_runs(areal):
    """(cell,cfg)별 관측 비영 0/1."""
    df = pd.read_csv(RESULTS_CSV, low_memory=False)
    df["areal"] = pd.to_numeric(df["areal_gcm2"], errors="coerce").round(1)
    g = df[(df.tag.str.startswith("g1=", na=False)) & (df.areal == areal)]
    g = g[~g.tag.str.contains(r"_hiN|_seedB|_N\d|_g2", regex=True, na=False)]
    if areal == 20.0:
        g = g[~g.layerFile.str.contains("layers_A", na=False)]
    else:
        g = g[g.layerFile.str.contains(f"layers_A{int(areal)}_", na=False)]
    pat = re.compile(r"^(g1=[+-][0-9.]+_Rb=[0-9.]+)__(?:A\d+_)?(.+)$")
    m = g.tag.str.extract(pat)
    g = g.assign(cell=m[0].values, cfg=m[1].values).dropna(
        subset=["cell", "cfg"])
    g["nz"] = (g.dose_Gy_per_primary > 0).astype(int)
    return g[["cell", "cfg", "nz", "edep_primary_MeV",
              "edep_secondary_MeV", "edep_MeV_per_primary"]]


def main():
    for AREAL in (10, 20):
        fe = pd.read_csv(os.path.join(OUT_DIR, f"feff_A{AREAL}.csv"))
        fe = grid_only(fe)
        fe["cell"] = ("g1=" + fe.g1.map("{:+.2f}".format)
                      + "_Rb=" + fe.Rb.map("{:.3f}".format))
        o = obs_runs(float(AREAL))
        d = o.merge(fe[["cell", "cfg", "F_eff"]], on=["cell", "cfg"])
        d["NF"] = N_PRIMARIES * d.F_eff
        # --- s 추정: N·F_eff < 0.1 조합 ---
        lo = d[d.NF < 0.1]
        s_per = lo.groupby("cell").agg(p=("nz", "mean"),
                                       n=("nz", "size")).reset_index()
        s_per["s"] = -np.log(1 - s_per.p.clip(upper=0.999)) / N_PRIMARIES
        print(f"\n=== A{AREAL}: N·F_eff<0.1 조합 ({len(lo)} runs, "
              f"{s_per.cell.nunique()} cells) ===")
        print(s_per.to_string(index=False,
                              float_format=lambda x: f"{x:.3e}"))
        # 셀 공통 s: 전체 풀 (1차 기대 없음에도 비영인 비율)
        p_all = lo.nz.mean()
        s_hat = -np.log(1 - p_all) / N_PRIMARIES
        print(f"  풀 추정: p={p_all:.3f} → s={s_hat:.3e} / primary")
        # 2차 선량 비중 확인 (해당 조합에서)
        nzr = lo[lo.nz == 1]
        if len(nzr):
            share = (nzr.edep_secondary_MeV
                     / nzr.edep_MeV_per_primary.clip(lower=1e-30))
            print(f"  N·F_eff<0.1 비영 런의 2차 선량 비중 중앙: "
                  f"{share.median():.2f} (n={len(nzr)})")
        # --- 개선 정량화: pred2 = 1-exp(-N(F_eff+s)) ---
        d2 = d.copy()
        d2["pred1"] = 1 - np.exp(-d2.NF)
        d2["pred2"] = 1 - np.exp(-N_PRIMARIES * (d2.F_eff + s_hat))
        cellp = d2.groupby("cell").agg(pred1=("pred1", "mean"),
                                       pred2=("pred2", "mean"),
                                       obs=("nz", "mean")).reset_index()
        rmse1 = np.sqrt(((cellp.pred1 - cellp.obs) ** 2).mean())
        rmse2 = np.sqrt(((cellp.pred2 - cellp.obs) ** 2).mean())
        print(f"  셀별 RMSE: 1차만 {rmse1:.3f} → +2차 {rmse2:.3f}")
        cellp[["g1", "Rb"]] = cellp.cell.str.extract(
            r"g1=([+-][0-9.]+)_Rb=([0-9.]+)").astype(float)
        for col in ("pred1", "pred2"):
            diffs = []
            for g1 in sorted(cellp.g1.unique()):
                dd = cellp[cellp.g1 == g1].sort_values("Rb")
                bo = boundary_pos(list(zip(dd.Rb, dd.obs)), None)
                bp = boundary_pos(list(zip(dd.Rb, dd[col])), None)
                diffs.append(None if (np.isnan(bo) or np.isnan(bp))
                             else abs(bp - bo))
            ok = [x for x in diffs if x is not None]
            print(f"  {col}: 경계 |Δ| 중앙 {np.median(ok):.2f}셀, "
                  f"최대 {max(ok):.2f}셀")


if __name__ == "__main__":
    main()
