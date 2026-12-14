# -*- coding: utf-8 -*-
"""
stepA15_feff_compare.py — 과업 A-2⑥⑦ + A-3 + A-4:
F_eff 기반 비영 비율 예측 vs MC 관측 비교.
"""
import ast
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stepA14_feff import obs_map, OUT_DIR, RESULTS_CSV, N_PRIMARIES
from stepA_transmission import G1S, RBS

NBIN = 65  # 구성 수(격자)


def boundary_pos(row, pred_or_obs):
    """한 γ1 행에서 비영 비율이 0.5를 넘는 Rb 위치(격자셀 단위 보간).
    Rb 오름차순 정렬, 선형 보간. 없으면 nan."""
    rb = np.array([r for r, _ in sorted(row)])
    v = np.array([x for _, x in sorted(row)])
    if np.all(v < 0.5) or np.all(v > 0.5):
        return np.nan
    for i in range(len(v) - 1):
        if (v[i] - 0.5) * (v[i + 1] - 0.5) <= 0:
            if v[i + 1] == v[i]:
                return float(i)
            return i + (0.5 - v[i]) / (v[i + 1] - v[i])
    return np.nan


def compare_cells(fe, obs_piv, n_cfg, tag=""):
    """셀별 예측·관측 비교 지표 출력. fe: DataFrame(g1,Rb,cfg,F_eff)."""
    pred = (fe.groupby(["g1", "Rb"]).F_eff
            .apply(lambda s: float(np.mean(1 - np.exp(-N_PRIMARIES * s))))
            .reset_index(name="pred"))
    m = pred.merge(obs_piv[["g1", "Rb", "nonzero", "n"]],
                   on=["g1", "Rb"], how="inner")
    m["resid"] = m.pred - m.nonzero
    ci = 1.96 * np.sqrt(m.pred * (1 - m.pred) / m.n)
    m["in_ci"] = np.abs(m.resid) <= ci
    print(f"\n=== {tag} ===")
    print(f"셀 수 {len(m)}, RMSE {np.sqrt((m.resid**2).mean()):.3f}, "
          f"CI 내 비율 {m.in_ci.mean():.2f}")
    for g1 in sorted(m.g1.unique()):
        d = m[m.g1 == g1].sort_values("Rb")
        print(f"  γ1={g1:+.1f}: "
              + " ".join(f"{r.Rb:g}:{r.nonzero:.2f}/{r.pred:.2f}"
                         for r in d.itertuples()))
    # 경계 위치 비교 (격자셀 단위)
    diffs = []
    for g1 in sorted(m.g1.unique()):
        d = m[m.g1 == g1]
        bo = boundary_pos(list(zip(d.Rb, d.nonzero)), None)
        bp = boundary_pos(list(zip(d.Rb, d.pred)), None)
        diffs.append((g1, bo, bp,
                      None if (np.isnan(bo) or np.isnan(bp)) else bp - bo))
    print("  경계 위치(셀 인덱스): γ1: obs/pred/Δ")
    for g1, bo, bp, d in diffs:
        print(f"    γ1={g1:+.1f}: {bo:.2f} / {bp:.2f} / "
              + (f"{d:+.2f}" if d is not None else "n/a"))
    n_big = sum(1 for _, _, _, d in diffs if d is not None and abs(d) > 2)
    print(f"  |Δ|>2셀 행 수: {n_big}/{sum(1 for x in diffs if x[3] is not None)}")
    return m, diffs


def grid_only(fe, g2v=5.5):
    return fe[(fe.g2.astype(str) == str(g2v))
              & (fe.event.fillna("").astype(str) == "")]


def main():
    # ---------------- A-2⑥: A10/A20 본격자 ----------------
    for AREAL in (10, 20):
        fe = pd.read_csv(os.path.join(OUT_DIR, f"feff_A{AREAL}.csv"))
        fe = grid_only(fe)
        obs = obs_map(float(AREAL))
        obs[["g1", "Rb"]] = obs.spec.str.extract(
            r"g1=([+-][0-9.]+)_Rb=([0-9.]+)").astype(float)
        compare_cells(fe, obs, NBIN, f"A{AREAL} 본격자 (γ2=5.5)")

    # ---------------- A-3: γ2 부분격자 표본 외 ----------------
    fe20 = pd.read_csv(os.path.join(OUT_DIR, "feff_A20.csv"))
    for g2v in (4.5, 7.0):
        fe = grid_only(fe20, g2v)
        obs = obs_map(20.0, g2=f"{g2v:g}")
        obs[["g1", "Rb"]] = obs.spec.str.extract(
            r"g1=([+-][0-9.]+)_Rb=([0-9.]+)").astype(float)
        # 런은 25구성(S + 5050쌍) — F_eff도 같은 25구성만 평균
        run_cfgs = [c for c in fe.cfg.unique()
                    if c.startswith("S_") or c.endswith("_5050")]
        fe = fe[fe.cfg.isin(run_cfgs)]
        compare_cells(fe, obs, 25, f"A20 γ2={g2v} 표본 외")

    # ---------------- A-2⑦: 공통 g vs 두께별 g (구모형 비교) ----------------
    print("\n=== 구모형 f·g 비교 적합 ===")
    for AREAL in (10, 20):
        fm = pd.read_csv(os.path.join(OUT_DIR, f"f_map_A{AREAL}.csv"))
        fm["f_list"] = fm.f_list.apply(ast.literal_eval)
        obs = obs_map(float(AREAL))
        obs[["g1", "Rb"]] = obs.spec.str.extract(
            r"g1=([+-][0-9.]+)_Rb=([0-9.]+)").astype(float)
        mm = fm.merge(obs[["g1", "Rb", "nonzero"]], on=["g1", "Rb"])
        best = (None, 1e9)
        for g in np.logspace(-3, 0, 121):
            pr = mm.f_list.apply(
                lambda fl: float(np.mean(
                    1 - np.exp(-N_PRIMARIES * np.asarray(fl) * g))))
            e = float(((pr - mm.nonzero) ** 2).mean())
            if e < best[1]:
                best = (g, e)
        print(f"  두께별 g A{AREAL}: g={best[0]:.3f} mse={best[1]:.4f}")
    # 공통 g: 두 두께 데이터를 합쳐 하나의 g
    allobs = []
    for AREAL in (10, 20):
        fm = pd.read_csv(os.path.join(OUT_DIR, f"f_map_A{AREAL}.csv"))
        fm["f_list"] = fm.f_list.apply(ast.literal_eval)
        obs = obs_map(float(AREAL))
        obs[["g1", "Rb"]] = obs.spec.str.extract(
            r"g1=([+-][0-9.]+)_Rb=([0-9.]+)").astype(float)
        mm = fm.merge(obs[["g1", "Rb", "nonzero"]], on=["g1", "Rb"])
        allobs.append(mm[["f_list", "nonzero"]])
    allm = pd.concat(allobs)
    best = (None, 1e9)
    for g in np.logspace(-3, 0, 121):
        pr = allm.f_list.apply(
            lambda fl: float(np.mean(
                1 - np.exp(-N_PRIMARIES * np.asarray(fl) * g))))
        e = float(((pr - allm.nonzero) ** 2).mean())
        if e < best[1]:
            best = (g, e)
    print(f"  공통 g={best[0]:.3f} mse={best[1]:.4f}")

    # F_eff 모형의 mse (비교용)
    for AREAL in (10, 20):
        fe = pd.read_csv(os.path.join(OUT_DIR, f"feff_A{AREAL}.csv"))
        fe = grid_only(fe)
        pred = (fe.groupby(["g1", "Rb"]).F_eff
                .apply(lambda s: float(
                    np.mean(1 - np.exp(-N_PRIMARIES * s))))
                .reset_index(name="pred"))
        obs = obs_map(float(AREAL))
        obs[["g1", "Rb"]] = obs.spec.str.extract(
            r"g1=([+-][0-9.]+)_Rb=([0-9.]+)").astype(float)
        m = pred.merge(obs[["g1", "Rb", "nonzero"]], on=["g1", "Rb"])
        print(f"  F_eff 모형 A{AREAL}: mse="
              f"{float(((m.pred-m.nonzero)**2).mean()):.4f} (무적합)")


if __name__ == "__main__":
    main()
