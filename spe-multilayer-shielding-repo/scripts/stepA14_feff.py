# -*- coding: utf-8 -*-
"""
stepA14_feff.py — 과업 A: 팬텀 도달 유효 투과 비율 F_eff (광선 추적).

기하(코드에서 확인):
  - 선원: GPS Plane Square halfx=halfy=0.5 m, z=-0.02 m,
          /gps/ang/type iso (전방 반구, cosθ·φ 균일)
  - 차폐: 1 m × 1 m 슬랩, 층은 z=0부터 위로 적층(외층→내측),
          층 물리두께 = 면밀도/밀도 (구성마다 다름)
  - 팬텀: 물 구 r=0.15 m, 중심 z = slab_top + 0.10 + 0.15

F_eff(cfg, spec) = 선원 입자 중 [궤적이 팬텀과 교차]이고
                   [강성 ≥ 그 궤적의 컷오프]인 입자의 비율
                 = mean_i[ 1{hit_i} · F(>R_c,i)/F(>R_lo) ]   (자유 매개변수 없음)

궤적별 컷오프: 층별 경로 면밀도 = areal_i × frac_i / cosθ
              (frac_i: 광선이 그 층 z-구간을 지나간 비율 —
               측면 탈출 광선은 부분 경로만 반영)
              이층은 내층부터 거꾸로 (기존 solve_two_layer와 동일 로직,
              벡터화).
"""
import os
import re
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from band_spectrum import (BandSpectrum, load_events, energy_to_rigidity)
from stepA_transmission import (material_tables, RangeTable, all_configs,
                                G1S, RBS, N_PRIMARIES, E_MIN, E_MAX,
                                cell_spec, mc_nonzero_map, parse_cell,
                                MATS5)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "results", "stepA")
RESULTS_CSV = os.path.join(ROOT, "geant4", "results_g42.csv")

N_RAYS = 10_000_000
R_LO = energy_to_rigidity(E_MIN)
R_HI = energy_to_rigidity(E_MAX)
RHO = {"Al": 2.70, "W": 19.3, "Water": 1.0, "HDPE": 0.94,
       "LiH": 0.82, "B4C": 2.52}          # DetectorConstruction.cc와 동일
PH_R, GAP = 0.15, 0.10                   # m


# --------------------------------------------------------------------------
# 벡터화된 T↔비정 역함수
# --------------------------------------------------------------------------
def make_inv(range_tabs):
    out = {}
    for m, tab in range_tabs.items():
        out[m] = (tab.logR, tab.logT, tab.R, tab.T)
    return out


def energy_at_vec(mat_key, tables, areal):
    """areal[g/cm²] 배열 → 필요 에너지 T[MeV] 배열. areal<=0 → 0."""
    logR, logT = tables[mat_key][0], tables[mat_key][1]
    a = np.asarray(areal, dtype=float)
    T = np.exp(np.interp(np.log(np.maximum(a, 1e-12)), logR, logT))
    return np.where(a > 0, T, 0.0)


def range_of_vec(mat_key, tables, T):
    logT2, Rarr, Tarr = tables[mat_key][3], tables[mat_key][2], tables[mat_key][3]
    # logR→logT 역방향이므로 T→R은 (logT, logR) 보간
    logR, logT = tables[mat_key][0], tables[mat_key][1]
    return np.exp(np.interp(np.log(np.maximum(T, 1e-6)), logT, logR))


def tmin_vec(layers, tables, frac, dz, areal_scale):
    """frac: (nray, nlayer) 각 층의 통과 비율. → T_min[nray]"""
    nray = frac.shape[0]
    # 층별 경로 면밀도 a_i = areal_i·frac_i/dz
    L = len(layers)
    a = np.stack([layers[k][1] * frac[:, k] / dz for k in range(L)], axis=1)
    # 내층(마지막)부터 거꾸로: 입사쪽 필요 에너지
    # range_k(T_in) ≥ range_k(T_residual) + a_k
    T = np.zeros(nray)
    for k in range(L - 1, -1, -1):
        mat = layers[k][0]
        r_res = range_of_vec(mat, tables, T)
        T = energy_at_vec(mat, tables, r_res + a[:, k])
    return T


# --------------------------------------------------------------------------
# 광선 샘플 + 구성별 기하 평가
# --------------------------------------------------------------------------
def sample_rays(n, seed=12345):
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(-0.5, 0.5, n)
    y0 = rng.uniform(-0.5, 0.5, n)
    cz = rng.uniform(0.0, 1.0, n)          # iso: cosθ 균일 (전방 반구)
    phi = rng.uniform(0.0, 2 * np.pi, n)
    st = np.sqrt(1.0 - cz * cz)
    return x0, y0, st * np.cos(phi), st * np.sin(phi), cz


def eval_config(layers, rays, tables):
    """구성 하나: 반환(hit_mask, R_c[hits], 통계 dict)."""
    x0, y0, dx, dy, dz = rays
    T_m = sum(a / RHO[m] for m, a in layers) * 1e-2     # cm→m
    zc = T_m + GAP + PH_R
    # --- box 교차 ---
    t_in = 0.02 / dz                                   # z: -0.02→0
    t_back = (T_m + 0.02) / dz                         # z: →T
    with np.errstate(divide="ignore"):
        t_x = np.where(dx > 0, (0.5 - x0) / np.maximum(dx, 1e-12),
                       np.where(dx < 0, (-0.5 - x0) / np.minimum(dx, -1e-12),
                                np.inf))
        t_y = np.where(dy > 0, (0.5 - y0) / np.maximum(dy, 1e-12),
                       np.where(dy < 0, (-0.5 - y0) / np.minimum(dy, -1e-12),
                                np.inf))
    t_exit = np.minimum(t_back, np.minimum(t_x, t_y))
    box_hit = t_exit > t_in
    z_exit = np.clip(-0.02 + dz * t_exit, 0.0, T_m)    # box 이탈 z (후면=T)
    # --- 구 교차 ---
    oc_x, oc_y, oc_z = x0 - 0.0, y0 - 0.0, (-0.02) - zc
    b2 = dx * oc_x + dy * oc_y + dz * oc_z
    disc = b2 * b2 - (oc_x**2 + oc_y**2 + oc_z**2) + PH_R**2
    hit = (disc > 0) & (-b2 - np.sqrt(np.maximum(disc, 0)) > 0)
    # --- hit 광선의 층별 frac ---
    ih = np.where(hit)[0]
    L = len(layers)
    frac = np.zeros((ih.size, L))
    z0l = 0.0
    for k, (m, a) in enumerate(layers):
        t_k = a / RHO[m] * 1e-2                        # 물리두께 m
        z_top = z0l + t_k
        frac[:, k] = np.clip((z_exit[ih] - z0l) / t_k, 0.0, 1.0) * box_hit[ih]
        z0l = z_top
    R_c = np.zeros(ih.size)
    tmin = tmin_vec(layers, tables, frac, dz[ih], 1.0)
    R_c = energy_to_rigidity(tmin)
    bypass = hit & ~box_hit                          # 슬랩 우회 적중
    stats = dict(G_geo=hit.mean(), n_hit=int(hit.sum()),
                 n_bypass=int(bypass.sum()),
                 cos_mean=float(dz[ih].mean()) if ih.size else np.nan,
                 cos_rms=float(dz[ih].std()) if ih.size else np.nan,
                 T_m=T_m)
    return ih, R_c, stats


# --------------------------------------------------------------------------
# 스펙트럼 가중: F(>R_c)/F0 축적 (Σw, Σw² — F_eff와 MC오차)
# --------------------------------------------------------------------------
def spec_weight(spec, R_c):
    """w = F(>R_c)/F(>R_lo). 1 MeV 미만 컷오프는 1, 3 GeV 초과는 0."""
    F0 = spec.integral_fluence(R_LO)
    w = spec.integral_fluence(np.maximum(np.clip(R_c, 0, R_HI), R_LO)) / F0
    return np.where(R_c <= R_HI, w, 0.0)


def spec_weight_tail(spec, R_c):
    """γ2 꼬리 기여분: F(>max(R_c,Rb))/F0."""
    F0 = spec.integral_fluence(R_LO)
    w = spec.integral_fluence(
        np.maximum(np.clip(R_c, 0, R_HI), max(spec.Rb, R_LO))) / F0
    return np.where(R_c <= R_HI, w, 0.0)


# --------------------------------------------------------------------------
# MC 관측 비영 비율 (A10/A20 본격자 + γ2 부분격자)
# --------------------------------------------------------------------------
def obs_map(areal, g2=None):
    df = pd.read_csv(RESULTS_CSV, low_memory=False)
    df["areal"] = pd.to_numeric(df["areal_gcm2"], errors="coerce").round(1)
    g = df[(df.tag.str.startswith("g1=", na=False)) & (df.areal == areal)]
    g = g[~g.tag.str.contains(r"_hiN|_seedB|_N\d", regex=True, na=False)]
    if g2 is None:
        g = g[~g.tag.str.contains("_g2", na=False)]
    else:
        g = g[g.tag.str.contains(f"_g2{g2}", na=False)]
    if areal == 20.0:
        g = g[~g.layerFile.str.contains("layers_A", na=False)]
    else:
        g = g[g.layerFile.str.contains(f"layers_A{int(areal)}_", na=False)]
    pat = re.compile(r"^(g1=[+-][0-9.]+_Rb=[0-9.]+).*?__(?:A\d+_)?(.+)$")
    m = g.tag.str.extract(pat)
    g = g.assign(spec=m[0].values, cfg=m[1].values).dropna(
        subset=["spec", "cfg"])
    g["nonzero"] = g.dose_Gy_per_primary > 0
    return g.groupby("spec").agg(nonzero=("nonzero", "mean"),
                                 n=("nonzero", "size")).reset_index()


# --------------------------------------------------------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    tabs = material_tables()
    tables = {m: RangeTable(df) for m, df in tabs.items()}
    inv = {m: (t.logR, t.logT, t.R, t.T) for m, t in tables.items()}
    rays = sample_rays(N_RAYS)
    print(f"rays: {N_RAYS}")

    _, events = load_events()
    # 스펙트럼 목록: 격자(γ2=5.5) + γ2 부분격자(4.5/7.0, A20) + SPE
    cells55 = [(g1, rb, 5.5) for g1 in G1S for rb in RBS]
    cells_g2 = [(g1, rb, g2v) for g2v in (4.5, 7.0)
                for g1 in (0.5, 1.5, 2.5, 3.5) for rb in RBS]

    geo_rows = []
    for AREAL in (10.0, 20.0, 30.0):
        splits = [(0.5, 0.5), (0.25, 0.75), (0.75, 0.25)] if AREAL < 30 \
            else [(0.5, 0.5)]
        cfgs = all_configs(AREAL, splits=splits)
        Feff = {}      # (cellkey) -> {cfg: feff}
        Wsum = {}      # (cellkey) -> {cfg: (Sw, Sw2)}
        spectra = {}
        for g1, rb, g2v in cells55 + cells_g2:
            spectra[(g1, rb, g2v)] = cell_spec(g1, rb, g2=g2v)
        if AREAL != 20.0:
            spectra = {k: v for k, v in spectra.items() if k[2] == 5.5}
        ev_specs = {name: spec for name, spec in events.items()}
        for nm, layers in cfgs:
            ih, R_c, st = eval_config(layers, rays, inv)
            geo_rows.append(dict(areal=AREAL, cfg=nm, **st))
            for key, spec in spectra.items():
                w = spec_weight(spec, R_c)
                Feff.setdefault(key, {})[nm] = w.sum() / N_RAYS
                Wsum.setdefault(key, {})[nm] = (w.sum(), (w * w).sum())
            for name, spec in ev_specs.items():
                key = ("SPE", name)
                w = spec_weight(spec, R_c)
                Feff.setdefault(key, {})[nm] = w.sum() / N_RAYS
                Wsum.setdefault(key, {})[nm] = (w.sum(), (w * w).sum())
        # cell×config 행렬 + MC 오차
        allr = []
        for key in Feff:
            g1, rb, g2v = key if key[0] != "SPE" else (np.nan, np.nan, key[0])
            evname = key[1] if key[0] == "SPE" else ""
            for nm, _ in cfgs:
                fe = Feff[key][nm]
                Sw, Sw2 = Wsum[key][nm]
                var = Sw2 / N_RAYS - fe * fe
                allr.append(dict(g1=g1, Rb=rb, g2=g2v, event=evname, cfg=nm,
                                 F_eff=fe,
                                 F_eff_err=np.sqrt(max(var, 0) / N_RAYS)))
        fe = pd.DataFrame(allr)
        fe.to_csv(os.path.join(OUT_DIR, f"feff_A{int(AREAL)}.csv"),
                  index=False)
        print(f"A{int(AREAL)}: F_eff matrix {fe.shape}")

    geo = pd.DataFrame(geo_rows)
    geo.to_csv(os.path.join(OUT_DIR, "geo_stats.csv"), index=False)
    print("\n== 기하 통계 ==")
    print(geo.groupby("areal").agg(
        G_geo=("G_geo", "mean"), G_geo_min=("G_geo", "min"),
        G_geo_max=("G_geo", "max"),
        bypass=("n_bypass", "mean"), hits=("n_hit", "mean"),
        cos_mean=("cos_mean", "mean")))


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"\nelapsed {time.time()-t0:.0f}s")
