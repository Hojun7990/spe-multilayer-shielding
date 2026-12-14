# -*- coding: utf-8 -*-
"""
band_spectrum.py — SPE 양성자 스펙트럼(Band 함수) 생성·스윕 도구

연구 목적: 입사 스펙트럼 경도를 연속 변수로 다루기 위해 Band 함수
파라미터 공간(γ1, Rb)을 격자 스윕하여 가상 SPE 스펙트럼을 생성하고,
역사적 이벤트(Tylka & Dietrich 카탈로그)를 앵커로 배치한다.

스펙트럼 형식: 고전 Band 함수 (Tylka & Dietrich 2009 / Raukunen 2018 관례)
  적분 강성 플루언스 [cm^-2]:
    F(>R) = J0 * R^(-γ1) * exp(-R/R0)                    , R <  Rb
    F(>R) = J0 * Rb^(-γ1) * exp(-Rb/R0) * (R/Rb)^(-γ2)   , R >= Rb
    Rb = (γ2 - γ1) * R0     [breakpoint rigidity]
    R in GV, F in cm^-2  (omnidirectional, event-integrated)

출력: 에너지(MeV)별 미분 플루언스 f(T) [cm^-2 MeV^-1] 테이블
      → OLTARIS 사용자 정의 스펙트럼 / GEANT4 GPS 소스로 사용
"""

import os
import sys
import json
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

M_PROTON = 938.272  # 양성자 질량 [MeV/c^2]

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_CSV = os.path.join(ROOT, "data", "spe_band_params.csv")
OUT_DIR = os.path.join(ROOT, "results", "spectra")


# ---------------------------------------------------------------------------
# 강성(rigidity) <-> 운동에너지 변환 (양성자)
# ---------------------------------------------------------------------------

def rigidity_to_energy(R_GV):
    """강성 R [GV] -> 양성자 운동에너지 T [MeV]"""
    p = R_GV * 1000.0  # 양성자: p[MeV/c] = R[GV] * 1000
    return np.sqrt(p * p + M_PROTON**2) - M_PROTON


def energy_to_rigidity(T_MeV):
    """양성자 운동에너지 T [MeV] -> 강성 R [GV]"""
    return np.sqrt(T_MeV * (T_MeV + 2.0 * M_PROTON)) / 1000.0


def dR_dT(T_MeV):
    """dR/dT [GV/MeV] — 미분 플루언스 단위 변환용"""
    return (T_MeV + M_PROTON) / (1000.0 * np.sqrt(T_MeV * (T_MeV + 2.0 * M_PROTON)))


# ---------------------------------------------------------------------------
# 고전 Band 함수 스펙트럼
# ---------------------------------------------------------------------------

class BandSpectrum:
    """고전 Band 함수 (강성 적분 플루언스) 스펙트럼.

    Parameters
    ----------
    J0 : float  정규화 계수 [cm^-2]
    g1 : float  저강성 거듭제곱 지수 γ1
    g2 : float  고강성 거듭제곱 지수 γ2
    R0 : float  특성 강성 [GV] (breakpoint Rb = (γ2-γ1)*R0)
    name : str  식별자
    """

    def __init__(self, J0, g1, g2, R0, name=""):
        self.J0 = float(J0)
        self.g1 = float(g1)
        self.g2 = float(g2)
        self.R0 = float(R0)
        self.name = name

    @property
    def Rb(self):
        """breakpoint rigidity [GV]"""
        return (self.g2 - self.g1) * self.R0

    @property
    def E_break(self):
        """breakpoint에 대응하는 운동에너지 [MeV]"""
        return rigidity_to_energy(self.Rb)

    def integral_fluence(self, R_GV):
        """적분 강성 플루언스 F(>R) [cm^-2]"""
        R = np.asarray(R_GV, dtype=float)
        Rb = self.Rb
        F = np.empty_like(R)
        lo = R < Rb
        F[lo] = self.J0 * R[lo] ** (-self.g1) * np.exp(-R[lo] / self.R0)
        C = self.J0 * Rb ** (-self.g1) * np.exp(-Rb / self.R0)
        hi = ~lo
        F[hi] = C * (R[hi] / Rb) ** (-self.g2)
        return F

    def fluence_above_energy(self, T_MeV):
        """에너지 T 이상 적분 플루언스 F(>T) [cm^-2]"""
        return self.integral_fluence(energy_to_rigidity(T_MeV))

    def differential_fluence_R(self, R_GV):
        """미분 플루언스 -dF/dR [cm^-2 GV^-1]"""
        R = np.asarray(R_GV, dtype=float)
        Rb = self.Rb
        f = np.empty_like(R)
        lo = R < Rb
        f[lo] = (self.J0 * R[lo] ** (-self.g1) * np.exp(-R[lo] / self.R0)
                 * (self.g1 / R[lo] + 1.0 / self.R0))
        hi = ~lo
        C = self.J0 * Rb ** (-self.g1) * np.exp(-Rb / self.R0)
        f[hi] = C * (R[hi] / Rb) ** (-self.g2) * (self.g2 / R[hi])
        return f

    def differential_fluence_T(self, T_MeV):
        """미분 플루언스 f(T) [cm^-2 MeV^-1] — 수송코드 입력용"""
        R = energy_to_rigidity(T_MeV)
        return self.differential_fluence_R(R) * dR_dT(T_MeV)

    def normalized_to(self, E_threshold=30.0, target=1.0e9):
        """F(>E_threshold)가 target이 되도록 J0 재정규화한 복사본 반환.

        스윕에서는 스펙트럼 '크기'가 아니라 '모양(경도)'의 영향만
        비교하기 위해 모든 격자 스펙트럼을 동일 임계 플루언스로 정규화한다.
        """
        factor = target / self.fluence_above_energy(E_threshold)
        return BandSpectrum(self.J0 * factor, self.g1, self.g2, self.R0,
                            name=self.name)

    def hardness_ratio(self, E_low=30.0, E_high=300.0):
        """경도 지표: F(>E_high)/F(>E_low) — 클수록 단단한 스펙트럼"""
        return (self.fluence_above_energy(E_high)
                / self.fluence_above_energy(E_low))

    def to_frame(self, E_grid):
        """(E, 미분플루언스, 적분플루언스) DataFrame"""
        return pd.DataFrame({
            "E_MeV": E_grid,
            "dF_dE_cm-2_MeV-1": self.differential_fluence_T(E_grid),
            "F_integral_cm-2": self.fluence_above_energy(E_grid),
        })


# ---------------------------------------------------------------------------
# 입출력
# ---------------------------------------------------------------------------

def load_events(path=DATA_CSV):
    """앵커 이벤트 CSV 로드 -> {name: BandSpectrum}"""
    df = pd.read_csv(path, comment="#")
    events = {}
    for _, r in df.iterrows():
        events[r["name"]] = BandSpectrum(
            r["J0"], r["gamma1"], r["gamma2"], r["R0_GV"], name=r["name"])
    return df, events


def export_spectrum(spec, out_csv, E_min=1.0, E_max=3000.0, n=200):
    """스펙트럼을 CSV로 저장 (수송코드 입력용 에너지-플루언스 테이블)"""
    E = np.logspace(np.log10(E_min), np.log10(E_max), n)
    spec.to_frame(E).to_csv(out_csv, index=False)
    return out_csv


def make_grid(g1_values, Rb_values, g2=5.5, norm_E=30.0, norm_target=1.0e9):
    """파라미터 격자 생성. Rb breakpoint [GV] 기준, J0는 동일 F(>30MeV)로 정규화."""
    grid = []
    for g1 in g1_values:
        for Rb in Rb_values:
            R0 = Rb / (g2 - g1)
            spec = BandSpectrum(1.0, g1, g2, R0,
                                name=f"g1={g1:+.2f}_Rb={Rb:.3f}")
            grid.append(spec.normalized_to(norm_E, norm_target))
    return grid


# ---------------------------------------------------------------------------
# 시각화
# ---------------------------------------------------------------------------

def plot_spectra(specs, out_png, title=""):
    E = np.logspace(np.log10(1), np.log10(3000), 200)
    fig, ax = plt.subplots(figsize=(7, 5))
    for s in specs:
        ax.loglog(E, s.differential_fluence_T(E), lw=1.6, label=s.name)
    ax.set_xlabel("Kinetic energy [MeV]")
    ax.set_ylabel(r"Differential fluence [cm$^{-2}$ MeV$^{-1}$]")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_param_map(specs, anchors, out_png):
    """(γ1, breakpoint energy) 공간에 격자점과 실제 사건 위치를 표시"""
    fig, ax = plt.subplots(figsize=(7, 5.5))
    g1s = [s.g1 for s in specs]
    Ebs = [s.E_break for s in specs]
    ax.scatter(g1s, Ebs, s=18, c="steelblue", alpha=0.6,
               label="sweep grid")
    ag = [s.g1 for s in anchors]
    ae = [s.E_break for s in anchors]
    ax.scatter(ag, ae, s=90, marker="*", c="crimson",
               edgecolor="k", zorder=5, label="historical GLEs")
    for s in anchors:
        ax.annotate(s.name, (s.g1, s.E_break), fontsize=6.5,
                    xytext=(4, 4), textcoords="offset points")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\gamma_1$ (low-rigidity index)")
    ax.set_ylabel("breakpoint energy [MeV]")
    ax.set_title("SPE Band parameter space — grid vs historical events")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 메인
# ---------------------------------------------------------------------------

def main():
    grid_dir = os.path.join(OUT_DIR, "grid")
    anchor_dir = os.path.join(OUT_DIR, "anchors")
    for d in (grid_dir, anchor_dir):
        os.makedirs(d, exist_ok=True)

    df, events = load_events()
    anchors = list(events.values())

    # 1) 앵커 이벤트 스펙트럼 내보내기 + 요약
    rows = []
    for s in anchors:
        export_spectrum(s, os.path.join(anchor_dir, f"{s.name}.csv"))
        rows.append({
            "name": s.name, "g1": s.g1, "g2": s.g2,
            "R0_GV": s.R0, "Rb_GV": s.Rb, "E_break_MeV": s.E_break,
            "F>30MeV": s.fluence_above_energy(30),
            "F>300MeV": s.fluence_above_energy(300),
            "hardness_300_30": s.hardness_ratio(30, 300),
        })
        print(f"{s.name:18s} g1={s.g1:+.2f} g2={s.g2:.2f} "
              f"Eb={s.E_break:8.1f} MeV  F>30={s.fluence_above_energy(30):.2e}  "
              f"F>300={s.fluence_above_energy(300):.2e}")
    pd.DataFrame(rows).to_csv(
        os.path.join(OUT_DIR, "anchors_summary.csv"), index=False)
    plot_spectra(anchors, os.path.join(anchor_dir, "anchors.png"),
                 "Historical SPE events (Band fits)")

    # 2) 스윕 격자 (γ1 × breakpoint) — γ2=5.5 기본, F(>30MeV)=1e9 정규화
    g1_values = [-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
    Rb_values = np.geomspace(0.1, 3.0, 8)  # breakpoint 0.1~3 GV
    grid = make_grid(g1_values, Rb_values, g2=5.5)

    rows = []
    for s in grid:
        export_spectrum(s, os.path.join(grid_dir, f"{s.name}.csv"))
        rows.append({
            "name": s.name, "g1": s.g1, "g2": s.g2,
            "Rb_GV": s.Rb, "E_break_MeV": s.E_break,
            "F>30MeV": s.fluence_above_energy(30),
            "F>300MeV": s.fluence_above_energy(300),
            "hardness_300_30": s.hardness_ratio(30, 300),
        })
    pd.DataFrame(rows).to_csv(
        os.path.join(OUT_DIR, "grid_summary.csv"), index=False)
    plot_param_map(grid, anchors, os.path.join(OUT_DIR, "param_map.png"))

    print(f"\ngrid: {len(grid)} spectra -> {grid_dir}")
    print(f"anchors: {len(anchors)} spectra -> {anchor_dir}")


if __name__ == "__main__":
    main()
