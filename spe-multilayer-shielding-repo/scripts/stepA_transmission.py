# -*- coding: utf-8 -*-
"""
stepA_transmission.py — A안 단계 4: 해석적 투과 컷오프 지도 (해석만, MC 불필요)

각 차폐 구성·두께마다 양성자가 팬텀에 닿는 데 필요한 최소 에너지를
정지능(CSDA 비정)에서 구하고, 그것을 강성 Rc로 바꾼 뒤 격자 셀별로
"샘플링된 입자 중 Rc 이상의 비율" f를 계산한다. 등방 입사는 t/cosθ
각도 평균한다. 그 다음

  - f 등치선을 비영 비율 지도의 0.5 경계와 비교하고 (두 두께에서 같은 f
    수준이 맞는지 — 1자유도 사전등록 검증)
  - f의 γ2 꼬리 기여분을 셀별로 나누고 (경계의 γ2 민감도 설명)
  - 역사적 SPE 12건의 f를 Table 3 포화 판정과 대조한다 (단계 9)

데이터 출처:
  - NIST PSTAR (physics.nist.gov ap_table-t.pl): Al, W, Polyethylene,
    Water — mass stopping power + CSDA range 표 (data/pstar/*.csv 캐시)
  - LiH, B4C는 PSTAR에 없다(Li·B 원소 없음) → Bethe-Bloch로 직접 계산
    (I: LiH 36.5 eV, B4C 84.7 eV — ICRU-49). 구현은 PSTAR 표(Al, PE,
    Water)와 교차검증한다.

한계(논문에 명시할 것):
  - 순수 1차 양성자 투과만 (2차 입자·핵반응 손실 없음) → 해석 f는
    몬테카를로 관측의 상한이다.
  - 각도 평균은 반구 등방(μ=cosθ 균일). 팬텀 유한 크기(반경 15cm, 25cm
    아래) 때문에 큰 θ 입자는 팬텀을 빗나간다 — 구성·셀에 일률적인
    바이어스라 경계 '모양' 비교에는 영향이 작다.
"""
import io
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from band_spectrum import (BandSpectrum, load_events, energy_to_rigidity,
                           rigidity_to_energy)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PSTAR_DIR = os.path.join(ROOT, "data", "pstar")
OUT_DIR = os.path.join(ROOT, "results", "stepA")
RESULTS_CSV = os.path.join(ROOT, "geant4", "results_g4.csv")

G2_GRID = 5.5
N_PRIMARIES = 5.0e4          # 메인 캠페인 런당 입자 수
E_MIN, E_MAX = 1.0, 3000.0   # 소스 히스토그램 샘플링 범위 [MeV]

G1S = [-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
RBS = [0.1, 0.163, 0.264, 0.430, 0.698, 1.135, 1.845, 3.0]

# ---------------------------------------------------------------------------
# PSTAR 가져오기 + 캐시
# ---------------------------------------------------------------------------

PSTAR_MATNOS = {  # 직접 표가 있는 재료
    "Al": "013", "W": "074", "HDPE": "221", "Water": "276",
    "H": "001", "C": "006",
}


def fetch_pstar(matno):
    os.makedirs(PSTAR_DIR, exist_ok=True)
    cache = os.path.join(PSTAR_DIR, f"pstar_{matno}.csv")
    if os.path.exists(cache):
        return pd.read_csv(cache)
    r = requests.post(
        "https://physics.nist.gov/cgi-bin/Star/ap_table-t.pl",
        data={"matno": matno, "ShowDefault": "on", "prog": "PSTAR"},
        timeout=30)
    r.raise_for_status()
    pat = r"-?[0-9]+\.?[0-9]*E[-+][0-9]+"
    rows = []
    for line in re.findall("((?:" + pat + r"\s+){6}0\.[0-9]+)<br>", r.text):
        v = line.split()
        rows.append(dict(T_MeV=float(v[0]), S_e=float(v[1]),
                         S_n=float(v[2]), S_t=float(v[3]),
                         csda_gcm2=float(v[4]), proj_gcm2=float(v[5]),
                         detour=float(v[6])))
    if not rows:
        raise RuntimeError(f"PSTAR matno {matno}: 표를 못 찾음")
    df = pd.DataFrame(rows)
    df.to_csv(cache, index=False)
    time.sleep(0.3)
    return df


# ---------------------------------------------------------------------------
# Bethe-Bloch (LiH, B4C — PSTAR에 없음) + 밀도 효과
# ---------------------------------------------------------------------------

K = 0.307075          # MeV·cm²/mol
M_E = 0.51099895      # MeV/c²
M_P = 938.272         # MeV/c²

# 재료: (Z/A 평균, I[eV], 밀도[g/cm³], 도체 여부)
# LiH, B4C는 화합물 전체 I(ICRU-49)로 단일 매질 취급.
BETHE_MATS = {
    "LiH": dict(ZA=4 / 7.948, I_eV=36.5, rho=0.82, conductor=False),
    "B4C": dict(ZA=26 / 55.255, I_eV=84.7, rho=2.52, conductor=False),
}


def _density_effect_params(I_eV, rho, ZA, conductor):
    """Sternheimer X0,X1,a,m,C,δ0 (ICRU-37 규칙)."""
    hvp = 28.816 * np.sqrt(rho * ZA)          # eV
    C = -(2.0 * np.log(I_eV / hvp) + 1.0)
    if I_eV < 100.0:
        if C <= -3.681:
            X0, X1 = 0.2, 2.0
        elif C <= -5.215:
            X0, X1 = -0.326 * C - 1.0, 2.0
        elif C <= -12.25:
            X0, X1 = -0.326 * C - 1.5, 3.0
        elif C <= -13.804:
            X0, X1 = -0.326 * C - 1.5, 4.0
        else:
            X0, X1 = -0.326 * C - 2.5, 5.0
    else:
        if C <= -5.215:
            X0, X1 = 0.2, 3.0
        elif C <= -12.25:
            X0, X1 = -0.326 * C - 1.5, 3.0
        elif C <= -13.804:
            X0, X1 = -0.326 * C - 1.5, 4.0
        else:
            X0, X1 = -0.326 * C - 2.5, 5.0
    Xa = -C / 4.6052
    m = 3.0
    a = 4.6052 * (Xa - X0) / (X1 - X0) ** m
    delta0 = 0.0 if conductor else 0.0  # δ0 영향 미미, 0으로 둠
    return X0, X1, a, m, C, delta0


def bethe_stopping(T_MeV, mat):
    """질량 정지능 [MeV·cm²/g] — Bethe-Bloch + Sternheimer 밀도 효과."""
    T = np.asarray(T_MeV, dtype=float)
    gamma = 1.0 + T / M_P
    b2 = 1.0 - 1.0 / gamma ** 2
    bg2 = b2 * gamma ** 2
    Tmax = (2 * M_E * bg2 /
            (1 + 2 * gamma * M_E / M_P + (M_E / M_P) ** 2))
    I = mat["I_eV"]
    X = np.log10(np.sqrt(T * (T + 2 * M_P)) / M_P)  # log10(βγ)
    X0, X1, a, m, C, d0 = _density_effect_params(
        I, mat["rho"], mat["ZA"], mat["conductor"])
    delta = np.where(
        X >= X1, 4.6052 * X + C,
        np.where(X >= X0, 4.6052 * X + a * (X1 - X) ** m + C,
                 d0 * 10 ** (2 * (X - X0))))
    I_MeV = I * 1e-6
    L = (0.5 * np.log(2 * M_E * bg2 * Tmax / I_MeV ** 2)
         - b2 - delta / 2.0)
    L = np.maximum(L, 0.05)   # 저에너지 쉘보정 없음 → 바닥 고정
    return K * mat["ZA"] / b2 * L


# ---------------------------------------------------------------------------
# 재료별 정지능 → CSDA 비정
# ---------------------------------------------------------------------------

def material_tables():
    """{재료: DataFrame(T_MeV, S_t, csda_gcm2)} — PSTAR 또는 Bethe."""
    tabs = {}
    for name, matno in PSTAR_MATNOS.items():
        df = fetch_pstar(matno)
        tabs[name] = df[["T_MeV", "S_t", "csda_gcm2"]].copy()
    for name, mat in BETHE_MATS.items():
        T = np.logspace(-1, 4, 1400)
        S = bethe_stopping(T, mat)
        df = pd.DataFrame({"T_MeV": T, "S_t": S, "csda_gcm2": np.nan})
        # CSDA 비정: 낮은 쪽부터 1/S 적분
        inv = np.where(S > 0, 1.0 / S, 0.0)
        df["csda_gcm2"] = np.concatenate(
            [[0.0], np.cumsum(0.5 * (inv[1:] + inv[:-1]) * np.diff(T))])
        tabs[name] = df
    return tabs


class RangeTable:
    """재료 하나의 T↔CSDA비정 양방향 보간 (로그축 단조)."""
    def __init__(self, df):
        d = df[df.T_MeV >= 0.5].copy()
        self.T = d.T_MeV.to_numpy()
        self.R = d.csda_gcm2.to_numpy()
        self.logT = np.log(self.T)
        self.logR = np.log(np.maximum(self.R, 1e-30))

    def range_of(self, T):
        return np.exp(np.interp(np.log(T), self.logT, self.logR))

    def energy_at(self, areal):
        return float(np.exp(np.interp(np.log(areal), self.logR, self.logT)))


def solve_two_layer(range_tabs, outer, outer_a, inner, inner_a):
    """입사 T에서 바깥층을 지난 잔여 에너지가 안쪽층 비정 이상이어야 한다.
    T_min을 이분 탐색."""
    Ro, Ri = range_tabs[outer], range_tabs[inner]

    def resid_after_outer(T):
        r0 = Ro.range_of(T)
        if r0 <= outer_a:
            return 0.0
        T2 = Ro.energy_at(r0 - outer_a)
        return T2

    def ok(T):
        return Ri.range_of(resid_after_outer(T)) >= inner_a

    lo, hi = 0.5, 9000.0
    if not ok(hi):
        return np.inf
    for _ in range(60):
        mid = (lo + hi) / 2
        if ok(mid):
            hi = mid
        else:
            lo = mid
    return hi


def solve_single(range_tabs, mat, areal):
    return range_tabs[mat].energy_at(areal)


# ---------------------------------------------------------------------------
# 구성 목록 (layers_*.txt 명명과 동일 규칙)
# ---------------------------------------------------------------------------

MATS5 = ["Al", "HDPE", "LiH", "B4C", "W"]
SPLITS = [(0.5, 0.5), (0.25, 0.75), (0.75, 0.25)]


def all_configs(total_areal, splits=SPLITS):
    """[(이름, [(mat, areal), ...]), ...] — 65구성 (splits 좁히면 부분집합)."""
    cfgs = []
    for m in MATS5:
        cfgs.append((f"S_{m}", [(m, total_areal)]))
    for a in MATS5:
        for b in MATS5:
            if a == b:
                continue
            for fo, fi in splits:
                nm = f"P_{a}-{b}_{int(fo*100)}{int(fi*100)}"
                cfgs.append((nm, [(a, total_areal * fo),
                                  (b, total_areal * fi)]))
    return cfgs


# ---------------------------------------------------------------------------
# 스펙트럼 투과 비율 f
# ---------------------------------------------------------------------------

def frac_above(spec, R_GV):
    """샘플링 범위 내 입자 중 강성 R 이상의 비율 (해석 적분 기준).
    샘플링 범위 밖(>3GeV→R>~4.1GV)은 히스토그램 절단과 동일하게 제외."""
    R_hi = energy_to_rigidity(E_MAX)
    R_lo = energy_to_rigidity(E_MIN)
    num = spec.integral_fluence(min(R_GV, R_hi))
    den = spec.integral_fluence(R_lo)
    return float(max(num, 0.0) / den)


def frac_above_split(spec, R_GV):
    """(f_lo, f_hi): Rc 이상 비율을 지수구간(R<Rb)과 γ2 꼬리(R>=Rb)로 분해."""
    Rb = spec.Rb
    f = frac_above(spec, R_GV)
    if R_GV >= Rb:
        return 0.0, f
    # Rc~Rb 구간 기여 + 꼬리 기여
    f_tail = frac_above(spec, Rb)
    f_mid = f - f_tail
    return f_mid, f_tail


def cell_spec(g1, Rb, g2=G2_GRID):
    R0 = Rb / (g2 - g1)
    s = BandSpectrum(1.0, g1, g2, R0)
    return s.normalized_to(30.0, 1.0e9)


def cfg_rc_mus(T_min_fn, total_areal, n_mu=41):
    """구성의 각도별 컷오프 강성 [μ × Rc] — 셀과 무관, 한 번만 계산."""
    mus = np.linspace(1.0 / (2 * n_mu), 1.0 - 1.0 / (2 * n_mu), n_mu)
    rcs = np.empty(n_mu)
    for j, mu in enumerate(mus):
        T = T_min_fn(total_areal / mu)
        rcs[j] = energy_to_rigidity(T) if np.isfinite(T) else np.inf
    return rcs


def cfg_f(spec, rcs):
    """f = μ 균일평균 F(>Rc(μ))/F(>E_min)."""
    F0 = spec.integral_fluence(energy_to_rigidity(E_MIN))
    R_hi = energy_to_rigidity(E_MAX)
    tot = tot_tail = 0.0
    for R in rcs:
        if not np.isfinite(R):
            continue
        R = min(R, R_hi)
        tot += spec.integral_fluence(R) / F0
        tot_tail += spec.integral_fluence(max(R, spec.Rb)) / F0
    return tot / len(rcs), tot_tail / len(rcs)


# ---------------------------------------------------------------------------
# MC 측: 셀별 비영 비율
# ---------------------------------------------------------------------------

def mc_nonzero_map(areal):
    df = pd.read_csv(RESULTS_CSV, low_memory=False)
    df["areal"] = pd.to_numeric(df["areal_gcm2"], errors="coerce")
    df["areal"] = df["areal"].round(1)
    g = df[(df.tag.str.startswith("g1=", na=False))
           & (df.areal == areal)
           & ~df.tag.str.contains("_g2", na=False)
           & ~df.tag.str.contains("_hiN", na=False)
           & ~df.tag.str.contains("_seedB", na=False)]
    if areal == 20.0:
        g = g[~g.layerFile.str.contains("layers_A", na=False)]
    else:
        g = g[g.layerFile.str.contains(f"layers_A{int(areal)}_", na=False)]
    # spec, layer 추출
    pat = re.compile(r"^(g1=[+-][0-9.]+_Rb=[0-9.]+)__(?:A10_|A30_)?(.+)$")
    gg = g.copy()
    m = gg["tag"].str.extract(pat)
    gg["spec"] = m[0]
    gg["layer"] = m[1]
    gg = gg.dropna(subset=["spec", "layer"])
    gg["nonzero"] = gg["dose_Gy_per_primary"] > 0
    piv = gg.groupby("spec")["nonzero"].mean()
    return piv


def parse_cell(spec_tag):
    m = re.match(r"g1=([+-][0-9.]+)_Rb=([0-9.]+)", spec_tag)
    return float(m.group(1)), float(m.group(2))


# ---------------------------------------------------------------------------
# 메인
# ---------------------------------------------------------------------------

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("== 정지능 표 구성 (PSTAR fetch + Bethe)")
    tabs = material_tables()
    ranges = {m: RangeTable(df) for m, df in tabs.items()}

    # Bethe 검증: PSTAR Al/Water와 Bethe 계산 비교 (구현 신뢰도)
    print("\n== Bethe 구현 검증 (PSTAR 대비, 총 정지능)")
    for name, mat in [("Al-check", dict(ZA=13/26.98, I_eV=166.0,
                                        rho=2.70, conductor=True)),
                      ("Water-check", dict(ZA=10/18.015, I_eV=75.0,
                                           rho=1.0, conductor=False))]:
        pstar = tabs["Al" if name.startswith("Al") else "Water"]
        Ts = np.array([20, 50, 100, 200, 300, 500, 800, 1000])
        mine = bethe_stopping(Ts, mat)
        ref = np.exp(np.interp(np.log(Ts), np.log(pstar.T_MeV),
                               np.log(pstar.S_t)))
        print(f"  {name}: T(MeV) mine/PSTAR = "
              + " ".join(f"{t:g}:{m/r:.3f}" for t, m, r
                         in zip(Ts, mine, ref)))

    # 단층 컷오프 에너지 (검산 출력)
    print("\n== 단층 컷오프 (20 g/cm², 수직입사)")
    for m in MATS5 + ["Water"]:
        T = ranges[m].energy_at(20.0)
        print(f"  {m:5s}: T_min={T:6.0f} MeV  Rc={energy_to_rigidity(T):.3f} GV")

    # 구성별 T_min(수직) + 각도평균용 함수
    for AREAL in (10.0, 20.0):
        print(f"\n===== 면밀도 {AREAL:g} g/cm² =====")
        cfgs = all_configs(AREAL)
        cfg_minT = {}
        for nm, layers in cfgs:
            if len(layers) == 1:
                mat, a = layers[0]
                fo = a / total if False else None
                cfg_minT[nm] = (lambda A, mat=mat:
                                ranges[mat].energy_at(A))
            else:
                (o, ao), (i, ai) = layers
                # 면밀도 A의 구성: 층 비율 유지 (각 층은 자기 몫의 면밀도)
                # 경사 입사: 각 층의 유효 면밀도 = a_i/μ → 전체 A/μ 스케일과 동일
                scale = AREAL / (ao + ai)
                cfg_minT[nm] = (lambda A, o=o, i=i, ao=ao, ai=ai, scale=scale:
                                solve_two_layer(ranges, o, ao * A / AREAL,
                                                i, ai * A / AREAL))

        # 구성별 Rc(μ) — 셀과 무관하게 한 번만
        rc_mus = {nm: cfg_rc_mus(cfg_minT[nm], AREAL) for nm, _ in cfgs}

        # 셀별 f + 예측 비영 비율 (Poisson: P(1회 이상 침적) = 1-e^{-N·f·g})
        rows = []
        for g1 in G1S:
            for Rb in RBS:
                spec = cell_spec(g1, Rb)
                fs = np.array([cfg_f(spec, rc_mus[nm])[0] for nm, _ in cfgs])
                fs_tail = [cfg_f(spec, rc_mus[nm])[1] for nm, _ in cfgs]
                rows.append(dict(g1=g1, Rb=Rb,
                                 f_min=float(fs.min()),
                                 f_med=float(np.median(fs)),
                                 f_max=float(fs.max()),
                                 f_list=fs.tolist(),
                                 tail_med=float(np.median(fs_tail)),
                                 spread=float(fs.max() /
                                              max(fs.min(), 1e-30))))
        fmap = pd.DataFrame(rows)
        fmap.to_csv(os.path.join(OUT_DIR, f"f_map_A{int(AREAL)}.csv"),
                    index=False)

        # MC 비영 비율과 대조
        try:
            piv = mc_nonzero_map(AREAL)
        except Exception as e:
            print(f"  MC 지도 실패: {e}")
            continue
        obs = {}
        for s, frac in piv.items():
            g1, Rb = parse_cell(s)
            obs[(g1, Rb)] = frac
        fmap["mc_nonzero"] = [obs.get((r.g1, r.Rb), np.nan)
                              for r in fmap.itertuples()]

        # 사전등록 시험: 기하 수용률 g 하나로 예측 비영 비율이 MC와 맞는가
        # pred = mean_cfg(1 - exp(-N·f·g)); g는 최소제곱으로 추정
        have_obs = fmap.dropna(subset=["mc_nonzero"])
        best = None
        for g_acc in np.logspace(-3, 0, 61):
            pred = have_obs.f_list.apply(
                lambda fl: float(np.mean(
                    1.0 - np.exp(-N_PRIMARIES * np.asarray(fl) * g_acc))))
            err = float(((pred - have_obs.mc_nonzero) ** 2).mean())
            if best is None or err < best[1]:
                best = (g_acc, err)
        g_hat = best[0]
        fmap["pred_nonzero"] = fmap.f_list.apply(
            lambda fl: float(np.mean(
                1.0 - np.exp(-N_PRIMARIES * np.asarray(fl) * g_hat))))
        fmap = fmap.drop(columns=["f_list"])
        print(f"  추정 기하 수용률 g={g_hat:.3f}  (rmse={best[1]**0.5:.3f})")

        edge = fmap[(fmap.mc_nonzero > 0) & (fmap.mc_nonzero < 1)]
        zeros = fmap[fmap.mc_nonzero == 0]
        ones = fmap[fmap.mc_nonzero == 1]
        print(f"  셀: 전부비영 {len(ones)}  경계(일부비영) {len(edge)}"
              f"  전부0 {len(zeros)}")
        if len(edge):
            print("  경계 셀의 f_med 범위: "
                  f"{edge.f_med.min():.2e} ~ {edge.f_med.max():.2e}")
            pe = fmap[(fmap.pred_nonzero > 0.2) & (fmap.pred_nonzero < 0.8)]
            print("  예측 경계(0.2~0.8) 셀 수: "
                  f"{len(pe)} / MC 경계 {len(edge)}")
            both = set(zip(edge.g1, edge.Rb)) & set(zip(pe.g1, pe.Rb))
            print(f"  겹침: {len(both)}셀")
        if len(ones):
            print("  전부비영 셀의 f_med 최소: "
                  f"{ones.f_med.min():.2e}  (예측 경계는 이 아래)")
        if len(zeros):
            print("  전부0 셀의 f_med 최대: "
                  f"{zeros.f_med.max():.2e}  (예측 경계는 이 위)")
        fmap.to_csv(os.path.join(
            OUT_DIR, f"f_vs_mc_A{int(AREAL)}.csv"), index=False)

        # γ2 꼬리 기여: 경계 셀에서 꼬리가 f의 몇 배인가
        if len(edge):
            e = edge.copy()
            e["tail_share"] = e.tail_med / e.f_med.clip(lower=1e-30)
            print("  경계 셀의 꼬리 기여(f_tail/f_med) 중앙값: "
                  f"{e.tail_share.median():.2f}")

    # 단계 9: 역사적 SPE — 자기 γ2로 f 계산, 포화 판정 대조
    print("\n== 역사적 SPE (단계 9): f vs Table 3 포화")
    _, events = load_events()
    cfgs20 = all_configs(20.0)
    rows = []
    rc_by_areal = {}
    # A30 GLE 런은 5050+단층 25구성만 존재 — 실제 런 구성만 f 평가
    SPLITS_RUN = {10.0: SPLITS, 20.0: SPLITS, 30.0: [(0.5, 0.5)]}
    for AREAL in (10.0, 20.0, 30.0):
        cfgs = all_configs(AREAL, splits=SPLITS_RUN[AREAL])
        m = {}
        for nm, layers in cfgs:
            if len(layers) == 1:
                mat, a = layers[0]
                m[nm] = cfg_rc_mus(
                    lambda A, mat=mat: ranges[mat].energy_at(A), AREAL)
            else:
                (o, ao), (i, ai) = layers
                m[nm] = cfg_rc_mus(
                    lambda A, o=o, i=i, ao=ao, ai=ai:
                    solve_two_layer(ranges, o, ao * A / AREAL,
                                    i, ai * A / AREAL), AREAL)
        rc_by_areal[AREAL] = (cfgs, m)
    for name, spec in events.items():
        for AREAL in (10.0, 20.0, 30.0):
            cfgs, rcs = rc_by_areal[AREAL]
            fs = [cfg_f(spec, rcs[nm])[0] for nm, _ in cfgs]
            rows.append(dict(event=name, g1=spec.g1, g2=spec.g2,
                             Rb=spec.Rb, areal=AREAL,
                             f_min=min(fs), f_med=float(np.median(fs)),
                             f_max=max(fs)))
    ev = pd.DataFrame(rows)
    ev.to_csv(os.path.join(OUT_DIR, "gle_f.csv"), index=False)
    for r in ev.itertuples():
        print(f"  {r.event:22s} γ1={r.g1:+.2f} γ2={r.g2:.2f} "
              f"@{r.areal:g}: f_med={r.f_med:.2e}")


if __name__ == "__main__":
    main()
