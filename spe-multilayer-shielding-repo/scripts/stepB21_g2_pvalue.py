#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""stepB21_g2_pvalue.py — 4차 지시서 과업1: γ₂ 1위 일치율의 귀무분포와 p값.

원 지표(문서 값과 재현 검증 완료):
  seed 대조 : seedB 실행 셀 32개 전체 — 공통 25구성 중 선량 0을 포함한
              최소 선량 구성(idxmin)이 두 지도에서 같으면 일치 → 7/32
              (부속: 양쪽 25구성 모두 비영인 9셀 → 0/9)
  γ₂ 대조   : 공통 25구성이 base(5.5)·변이 지도 모두에서 전부 비영인 셀
              (4.5→10셀, 7→7셀) — base 쪽은 전체 ~90구성(0 포함)에서,
              변이쪽은 25구성에서 최소 선량 → 2/10, 0/7

귀무 모형 (γ₂ 효과 = 0):
  진값 μ = 기본 seed(γ₂=5.5) 런의 dose_Gy_per_primary, σ = dose_Gy_sigma.
  γ₂ 쌍: 같은 기본 seed → 쌍 간 공통난수 상관 ρ = ICC = +0.163 (stepB19)
    dose_side,c = μ + σ·(√ρ·Z0 + √(1−ρ)·Z_side,c)
  시드 쌍: 다른 seed → ρ = 0.
  μ=0 구성 처리(두 버전 병기):
    잠금(lock)   : 진값 0 고정 → idxmin 규칙상 양쪽이 같은 첫 0구성을
                   골라 일치율 상향 편향 (보고용 상한).
    포아송 보강  : λ = N·(κ·F_pen + s_pen)로 적중수~Poisson, 적중 시
                   선량 = 적중수·d_hit/N (d_hit = 셀 내 비영 구성의
                   dose·N/λ 중앙값) — μ=0 측정의 실제 의미를 반영.

p값(단측): 귀무에서 일치 수가 관측 이하일 확률.
"""
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stepA14_feff import RESULTS_CSV

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "stepB")
os.makedirs(OUT, exist_ok=True)

ICC = 0.163          # stepB19 측정 공통난수 상관
NREP = 20000
RNG = np.random.default_rng(20261202)
N_GRID = 5e4
KAPPA = 0.800        # 정본 κ_pen (stepB18)
S_PEN = 1.641e-6     # A20 정본 s_pen (stepB14 재추정)


def load_fpen():
    """A20: (cell,cfg) → F_pen (광선추적 정본, buggy 기하에 대응)."""
    f = pd.read_csv(os.path.join(OUT, "feff_pencil_all.csv"))
    f = f[f.areal == 20.0]
    return {(r.spec, r.cfg): r.F_pen for r in f.itertuples()}


FPEN = load_fpen()


def lam_of(cell, cfg):
    return N_GRID * (KAPPA * FPEN.get((cell, cfg), 0.0) + S_PEN)


def dhit_cell(a_mu, cell, cfgs):
    """셀 내 비영 구성의 적중당 선량 중앙값 (Gy/적중)."""
    vals = []
    for c in cfgs:
        l = lam_of(cell, c)
        if a_mu.get(c, 0) > 0 and l > 0:
            vals.append(a_mu[c] * N_GRID / l)
    return np.median(vals) if vals else np.nan


def load_maps():
    """A20: cell → side('5.5','4.5','7','seedB') → cfg → (dose, sigma)."""
    df = pd.read_csv(RESULTS_CSV, low_memory=False)
    df["areal"] = pd.to_numeric(df.areal_gcm2, errors="coerce").round(1)
    d = df[df.areal == 20.0].copy()
    pat = re.compile(
        r"^(g1=[+-][0-9.]+_Rb=[0-9.]+)(_g2([0-9.]+))?__(?:A\d+_)?"
        r"(.+?)(_seedB)?$")
    m = d.tag.str.extract(pat)
    d = d.assign(cell=m[0], g2v=m[2].fillna("5.5"), cfg=m[3],
                 seedb=m[4].notna())
    d = d.dropna(subset=["cell", "cfg"])
    d = d[~d.tag.str.contains(r"_hiN|_N\d|hiNb", regex=True, na=False)]
    maps = {}
    for (cell, side), g in d.groupby(
            ["cell", d.g2v.where(~d.seedb, "seedB")]):
        maps.setdefault(cell, {})[side] = g.groupby("cfg")[
            ["dose_Gy_per_primary", "dose_Gy_sigma"]].first()
    return maps


def observed(maps):
    """원 지표 재현 — 문서 값(7/32, 0/9, 2/10, 0/7)과 대조."""
    out = {}
    # --- seed 대조: 32셀 전부, 공통 구성 중 0 포함 최소 선량 ---
    rows = []
    for cell, mm in maps.items():
        if "5.5" not in mm or "seedB" not in mm:
            continue
        c = mm["5.5"].index.intersection(mm["seedB"].index)
        if not len(c):
            continue
        a, b = mm["5.5"].loc[c], mm["seedB"].loc[c]
        wa, wb = a.dose_Gy_per_primary.idxmin(), \
            b.dose_Gy_per_primary.idxmin()
        rows.append(dict(cell=cell, wa=wa, wb=wb, agree=wa == wb,
                         allnz=(a.dose_Gy_per_primary > 0).all()
                         and (b.dose_Gy_per_primary > 0).all()))
    r = pd.DataFrame(rows)
    out["seed대조"] = r
    print(f"seed대조: {int(r.agree.sum())}/{len(r)} "
          f"(전구성비영 한정 {int(r[r.allnz].agree.sum())}/"
          f"{int(r.allnz.sum())})")

    # --- γ₂: 공통 구성 전부 비영인 셀; base=전체구성 inc0, 변이=25구성 ---
    for s2 in ("4.5", "7"):
        rows = []
        for cell, mm in maps.items():
            if "5.5" not in mm or s2 not in mm:
                continue
            c = mm["5.5"].index.intersection(mm[s2].index)
            a, b = mm["5.5"].loc[c], mm[s2].loc[c]
            if not ((a.dose_Gy_per_primary > 0).all()
                    and (b.dose_Gy_per_primary > 0).all()):
                continue
            wa = mm["5.5"].dose_Gy_per_primary.idxmin()   # 전체 구성
            wb = b.dose_Gy_per_primary.idxmin()
            rows.append(dict(cell=cell, wa=wa, wb=wb, agree=wa == wb))
        r = pd.DataFrame(rows)
        out[f"γ₂={s2}"] = r
        print(f"γ₂={s2}: 전구성비영 {len(r)}셀, 일치 "
              f"{int(r.agree.sum())}/{len(r)}")
    return out


def draw_pair(cell, cfgs, mu, sg, rho, zero_mode, dhit, rng):
    """두 지도의 선량 추출. μ>0: clip가우시안; μ=0: 잠금 또는 포아송."""
    n = len(cfgs)
    z0 = rng.standard_normal(NREP)
    z1 = rng.standard_normal((NREP, n))
    z2 = rng.standard_normal((NREP, n))
    d1 = mu + sg * (np.sqrt(rho) * z0[:, None] + np.sqrt(1 - rho) * z1)
    d2 = mu + sg * (np.sqrt(rho) * z0[:, None] + np.sqrt(1 - rho) * z2)
    zero = mu <= 0
    if zero.any() and zero_mode == "poisson":
        lams = np.array([lam_of(cell, c) for c in cfgs])
        for k in np.where(zero)[0]:
            h1 = rng.poisson(lams[k], NREP)
            h2 = rng.poisson(lams[k], NREP)
            d1[:, k] = h1 * dhit / N_GRID
            d2[:, k] = h2 * dhit / N_GRID
    else:
        d1[:, zero] = 0.0
        d2[:, zero] = 0.0
    return np.clip(d1, 0, None), np.clip(d2, 0, None)


def sim_seed(maps, r, zero_mode, rng=RNG):
    """seed 대조 귀무: 공통 25구성, ρ=0, idxmin(0 포함)."""
    cnt = np.zeros(NREP, dtype=int)
    for cell in r.cell:
        mm = maps[cell]
        c = mm["5.5"].index.intersection(mm["seedB"].index)
        mu = mm["5.5"].loc[c, "dose_Gy_per_primary"].values
        sg = mm["5.5"].loc[c, "dose_Gy_sigma"].values
        dh = dhit_cell(dict(zip(c, mu)), cell, list(c))
        if np.isnan(dh):
            dh = np.median(mu[mu > 0] * N_GRID) if (mu > 0).any() else 1e-12
        d1, d2 = draw_pair(cell, list(c), mu, sg, 0.0, zero_mode, dh, rng)
        cnt += (d1.argmin(1) == d2.argmin(1)).astype(int)
    return cnt, len(r)


def sim_g2(maps, r, s_var, rho, zero_mode, rng=RNG):
    """γ₂ 귀무: base 전체구성 vs 변이 25구성, 상관 ρ, idxmin(0 포함)."""
    cnt = np.zeros(NREP, dtype=int)
    for cell in r.cell:
        mm = maps[cell]
        base = mm["5.5"]
        cv = base.index.intersection(mm[s_var].index)
        muA = base.dose_Gy_per_primary.values
        sgA = base.dose_Gy_sigma.values
        muB = base.loc[cv, "dose_Gy_per_primary"].values
        sgB = base.loc[cv, "dose_Gy_sigma"].values
        dh = dhit_cell(dict(zip(base.index, muA)), cell, list(base.index))
        if np.isnan(dh):
            dh = np.median(muA[muA > 0] * N_GRID) \
                if (muA > 0).any() else 1e-12
        z0 = rng.standard_normal(NREP)
        z1 = rng.standard_normal((NREP, len(muA)))
        z2 = rng.standard_normal((NREP, len(muB)))
        dA = muA + sgA * (np.sqrt(rho) * z0[:, None]
                          + np.sqrt(1 - rho) * z1)
        dB = muB + sgB * (np.sqrt(rho) * z0[:, None]
                          + np.sqrt(1 - rho) * z2)
        for side, (mu, arr, cfgs) in {"A": (muA, dA, list(base.index)),
                                      "B": (muB, dB, list(cv))}.items():
            zero = mu <= 0
            if zero.any() and zero_mode == "poisson":
                lams = np.array([lam_of(cell, c) for c in cfgs])
                for k in np.where(zero)[0]:
                    h = rng.poisson(lams[k], NREP)
                    arr[:, k] = h * dh / N_GRID
            else:
                arr[:, zero] = 0.0
        dA = np.clip(dA, 0, None)
        dB = np.clip(dB, 0, None)
        cnt += (dA.argmin(1) == dB.argmin(1)).astype(int)
    return cnt, len(r)


def main():
    maps = load_maps()
    print("=== 관측 지표 재현 (문서 값: seed 7/32(0/9), γ₂ 2/10·0/7) ===")
    obs = observed(maps)

    rows_out = []
    print(f"\n=== 귀무분포 몬테카를로 (반복 {NREP}회) ===")
    for zm in ("poisson", "lock"):
        print(f"--- μ=0 처리: {zm} ---")
        cnt, kmax = sim_seed(maps, obs["seed대조"], zm)
        o = int(obs["seed대조"].agree.sum())
        p = (cnt <= o).mean()
        print(f"seed대조 [독립]: 관측 {o}/{kmax}  귀무 평균 "
              f"{cnt.mean():.1f} ({cnt.mean()/kmax:.1%})  "
              f"P(≤관측)={p:.4f}")
        rows_out.append(dict(pair="seed대조", zero_mode=zm, rho=0.0,
                             obs=o, n=kmax, null_mean=cnt.mean(), p=p))
        for s2, rho, lab in [("4.5", ICC, "ICC 0.163"),
                             ("7", ICC, "ICC 0.163"),
                             ("4.5", 0.0, "민감도 ρ=0"),
                             ("7", 0.0, "민감도 ρ=0"),
                             ("4.5", 0.31, "민감도 ρ=0.31"),
                             ("7", 0.31, "민감도 ρ=0.31")]:
            pair = f"γ₂={s2}"
            cnt, kmax = sim_g2(maps, obs[pair], s2, rho, zm)
            o = int(obs[pair].agree.sum())
            p = (cnt <= o).mean()
            print(f"{pair} [{lab}]: 관측 {o}/{kmax}  귀무 평균 "
                  f"{cnt.mean():.2f} ({cnt.mean()/kmax:.1%})  "
                  f"P(≤관측)={p:.4f}")
            rows_out.append(dict(pair=pair, zero_mode=zm, rho=rho, obs=o,
                                 n=kmax, null_mean=cnt.mean(), p=p))
    pd.DataFrame(rows_out).to_csv(
        os.path.join(OUT, "g2_winner_null.csv"), index=False)
    print("\n저장:", os.path.join(OUT, "g2_winner_null.csv"))
    print("p = P(귀무 일치수 ≤ 관측). 작을수록 잡음만으론 설명 어려움.")
    print("주의: μ=0 구성을 진값 0으로 고정 → 귀무 일치율은 상향 편향 가능.")


if __name__ == "__main__":
    main()
